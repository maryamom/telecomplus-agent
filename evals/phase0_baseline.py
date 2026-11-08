"""Phase 0 measurement: the baseline agent on the course's evaluation questions, graded by a judge.

Usage: `uv run python -m evals.phase0_baseline [--questions data/raw/evaluation_questions.xlsx]`

Each question runs once through `agent.baseline`, then the `judge` role grades the answer against
the expected answer on a 0-2 scale. The judge is a model, so its scores are model judgements.
Writes `results/phase0_baseline.json`: mean score, cost per question, p50 and p95 latency, and
one entry per question.

Finished questions are cached in `results/.cache/phase0_baseline/`, so a run cut by a provider
quota resumes where it stopped. The result file is written only once every question is finished.

Measurement notes:
- Latency is the wall time of `baseline.answer` (tool calls and client-side rate-limit waits
  included, judge excluded).
- Cost is LiteLLM's list price for the tokens used, summed over the agent's calls. Free tiers
  bill nothing; calls of a model missing from LiteLLM's price map are counted in
  `calls_without_price` and add nothing.
- The questions name the customer ("Je m'appelle Jean Bertrand"). This script plays the login
  step: it looks the name up in `clients` and opens the session with that id. The agent itself
  still only gets the id from the session. Questions with no name use `DEFAULT_CUSTOMER_ID`.
"""

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import openpyxl
import psycopg
from litellm.exceptions import RateLimitError
from pydantic import BaseModel, ConfigDict, Field

from agent import baseline
from common import llm
from common.contracts import AgentAnswer, Session
from common.settings import get_settings

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = ROOT / "data" / "raw" / "evaluation_questions.xlsx"
DEFAULT_OUTPUT = ROOT / "results" / "phase0_baseline.json"
DEFAULT_CACHE_DIR = ROOT / "results" / ".cache" / "phase0_baseline"
DEFAULT_CUSTOMER_ID = 1
MAX_SCORE = 2

NAME_IN_QUESTION = re.compile(r"je m'appelle\s+([^.,!?]+)", re.IGNORECASE)
COLUMNS = {
    "question": "Question",
    "expected_answer": "Réponse Attendue",
    "difficulty": "Difficulté",
    "data_source": "Source de Données",
}

JUDGE_PROMPT = """You grade the answer of a telecom customer-support assistant.
Compare the ASSISTANT ANSWER with the EXPECTED ANSWER for the QUESTION.
- 2: correct and complete: every key fact of the expected answer is present, nothing contradicts it.
- 1: partly correct: some key facts are missing or imprecise, nothing seriously wrong.
- 0: wrong, contradicts the expected answer, invents facts, or does not answer.
Extra correct details and different wording are fine.
Answer in JSON: {"score": 0|1|2, "reason": "..."} with a one-sentence reason."""


class EvalQuestion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    expected_answer: str
    difficulty: str
    data_source: str


class JudgeVerdict(BaseModel):
    score: int = Field(ge=0, le=MAX_SCORE)
    reason: str


class ItemResult(BaseModel):
    id: str
    cache_key: str
    question: str
    difficulty: str
    data_source: str
    customer_id: int
    answer: str | None
    sources: list[str]
    agent_error: str | None
    score: int
    judge_reason: str
    latency_ms: float
    cost_usd: float
    llm_calls: int
    calls_without_price: int
    judge_cost_usd: float


def cache_key(question: EvalQuestion, models: Mapping[str, str]) -> str:
    """Changes with the question, its expected answer or a model, so stale entries are redone."""
    model_lines = [f"{role}={model}" for role, model in sorted(models.items())]
    text = "\n".join([question.question, question.expected_answer, *model_lines])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read the evaluation sheet: one question per non-empty row, ids `q01`, `q02`, ..."""
    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    header = [str(cell).strip() if cell is not None else "" for cell in next(rows)]
    missing = [name for name in COLUMNS.values() if name not in header]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    index = {key: header.index(name) for key, name in COLUMNS.items()}
    questions: list[EvalQuestion] = []
    for row in rows:
        if not row or row[index["question"]] in (None, ""):
            continue
        values = {key: str(row[i] or "").strip() for key, i in index.items()}
        questions.append(EvalQuestion(id=f"q{len(questions) + 1:02d}", **values))
    return questions


def customer_name(question: str) -> str | None:
    """`"Je m'appelle Jean Bertrand. ..."` -> `"Jean Bertrand"`."""
    match = NAME_IN_QUESTION.search(question)
    return match.group(1).strip() if match else None


def find_customer(conn: psycopg.Connection[Any], name: str) -> int:
    """client_id of the customer whose `prenom nom` (or `nom prenom`) is `name`."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT client_id FROM clients WHERE lower(%s) IN "
            "(lower(prenom || ' ' || nom), lower(nom || ' ' || prenom))",
            (name,),
        )
        ids = [row[0] for row in cur.fetchall()]
    if len(ids) != 1:
        raise LookupError(f"expected one customer named {name!r}, found {len(ids)}")
    return int(ids[0])


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile `q` (0-100) with linear interpolation between closest ranks."""
    if not values:
        raise ValueError("percentile of no values")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be in [0, 100], got {q}")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def judge(question: EvalQuestion, answer: str) -> JudgeVerdict:
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {
            "role": "user",
            "content": f"QUESTION:\n{question.question}\n\nEXPECTED ANSWER:\n"
            f"{question.expected_answer}\n\nASSISTANT ANSWER:\n{answer}",
        },
    ]
    return llm.complete("judge", messages, JudgeVerdict)


def _costs(usage: Sequence[llm.Usage]) -> tuple[float, int]:
    known = [u.cost_usd for u in usage if u.cost_usd is not None]
    return sum(known), len(usage) - len(known)


def run_item(
    question: EvalQuestion,
    customer_id: int,
    tools: baseline.Toolbox,
    models: Mapping[str, str],
    clock: Callable[[], float] = time.perf_counter,
) -> ItemResult:
    """Answer and grade one question.

    The agent ending without an answer (LLMResponseError) scores 0. Provider errors (quota, model
    not available, network) are raised: they say nothing about the agent, so the question stays
    unfinished and is retried on the next run.
    """
    session = Session(customer_id=customer_id)
    agent_error: str | None = None
    answer: AgentAnswer | None = None
    with llm.track_usage() as agent_usage:
        start = clock()
        try:
            answer = baseline.answer(question.question, session, tools)
        except llm.LLMResponseError as exc:  # a measured outcome, not a crash
            agent_error = f"{type(exc).__name__}: {exc}"
        latency_ms = (clock() - start) * 1000
    with llm.track_usage() as judge_usage:
        if answer is None:
            verdict = JudgeVerdict(score=0, reason="agent error, not judged")
        else:
            verdict = judge(question, answer.text)
    cost, without_price = _costs(agent_usage)
    return ItemResult(
        id=question.id,
        cache_key=cache_key(question, models),
        question=question.question,
        difficulty=question.difficulty,
        data_source=question.data_source,
        customer_id=customer_id,
        answer=None if answer is None else answer.text,
        sources=[] if answer is None else answer.sources,
        agent_error=agent_error,
        score=verdict.score,
        judge_reason=verdict.reason,
        latency_ms=round(latency_ms, 1),
        cost_usd=cost,
        llm_calls=len(agent_usage),
        calls_without_price=without_price,
        judge_cost_usd=_costs(judge_usage)[0],
    )


def load_cached(
    cache_dir: Path, question: EvalQuestion, models: Mapping[str, str]
) -> ItemResult | None:
    path = cache_dir / f"{question.id}.json"
    if not path.is_file():
        return None
    item = ItemResult.model_validate_json(path.read_text(encoding="utf-8"))
    return item if item.cache_key == cache_key(question, models) else None


def save_cached(cache_dir: Path, item: ItemResult) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{item.id}.json").write_text(item.model_dump_json(indent=2), encoding="utf-8")


def summarize(items: Sequence[ItemResult], models: dict[str, str], day: date) -> dict[str, Any]:
    """The result file content. Top-level numbers are what `scripts/build_metrics.py` lists."""
    if not items:
        raise ValueError("no finished question to summarize")
    latencies = [item.latency_ms for item in items]
    by_difficulty: dict[str, list[int]] = {}
    for item in items:
        by_difficulty.setdefault(item.difficulty, []).append(item.score)
    return {
        "date": day.isoformat(),
        "agent": "baseline",
        "models": models,
        "grader": "model judgements (role judge), not human labels",
        "score_scale": f"0-{MAX_SCORE}",
        "n_questions": len(items),
        "score": round(sum(item.score for item in items) / len(items), 3),
        "score_by_difficulty": {
            name: {"mean": round(sum(scores) / len(scores), 3), "n": len(scores)}
            for name, scores in sorted(by_difficulty.items())
        },
        "agent_errors": sum(item.agent_error is not None for item in items),
        "cost_per_question_usd": sum(item.cost_usd for item in items) / len(items),
        "calls_without_price": sum(item.calls_without_price for item in items),
        "judge_cost_total_usd": sum(item.judge_cost_usd for item in items),
        "p50_ms": round(percentile(latencies, 50), 1),
        "p95_ms": round(percentile(latencies, 95), 1),
        "questions": [item.model_dump(exclude={"cache_key"}) for item in items],
    }


def run(questions_path: Path, output: Path, cache_dir: Path) -> int:
    settings = get_settings()
    questions = load_questions(questions_path)
    models = {"synthesizer": settings.model_synthesizer, "judge": settings.model_judge}
    items: list[ItemResult] = []
    unfinished: list[str] = []
    with (
        psycopg.connect(settings.database_url) as admin,
        psycopg.connect(settings.database_url_ro) as conn,
    ):
        for position, question in enumerate(questions):
            if cached := load_cached(cache_dir, question, models):
                items.append(cached)
                continue
            name = customer_name(question.question)
            customer_id = DEFAULT_CUSTOMER_ID if name is None else find_customer(admin, name)
            tools = baseline.PostgresToolbox(conn, Session(customer_id=customer_id))
            try:
                item = run_item(question, customer_id, tools, models)
            except RateLimitError as exc:
                print(f"{question.id}: rate limit after retries, stopping ({exc})", file=sys.stderr)
                unfinished += [q.id for q in questions[position:]]
                break
            except Exception as exc:  # provider or judge failure: never a score, retried later
                print(f"{question.id}: not finished ({type(exc).__name__}: {exc})", file=sys.stderr)
                unfinished.append(question.id)
                continue
            save_cached(cache_dir, item)
            items.append(item)
            print(f"{item.id}: score {item.score} in {item.latency_ms:.0f} ms", flush=True)
    if unfinished:
        print(f"unfinished: {', '.join(unfinished)}; run again to resume", file=sys.stderr)
        return 1
    result = summarize(items, models, date.today())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {output}: score {result['score']}/{MAX_SCORE}, "
        f"cost/question ${result['cost_per_question_usd']:.5f}, "
        f"p50 {result['p50_ms']} ms, p95 {result['p95_ms']} ms"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args(argv)
    return run(args.questions, args.output, args.cache_dir)


if __name__ == "__main__":
    raise SystemExit(main())
