"""Evaluation runner: one agent on a test set, graded by checkers first and the judge where needed.

Usage: `uv run python -m evals.run_eval --set smoke|full --runs N --agent baseline|graph
[--testset PATH]`

Grading per item type (scores are on a 0-2 scale, like the judge rubric):
- faq, account, both, multi_turn: the `judge` role grades the answer (mean of correct / grounded /
  complete). A judge failure gives NO score: the item is stored with `judge_error`, left out of
  every mean and not cached, so the next run retries it. These are model judgements.
- account, both: also an execution check of the rows returned by the last successful SQL query of
  the agent against the rows of `reference_sql`. Execution accuracy is the share of these items
  that match; an agent that ran no query fails the check. Two versions: strict (result sets
  identical, `checkers.execution_match`) and relaxed (every reference column present in the
  result, extra columns ignored, `checkers.execution_match_relaxed`); the relaxed one is the
  headline `execution_accuracy`, the strict one is `execution_accuracy_strict`.
- The judge also receives the evidence the agent retrieved (FAQ passages, SQL rows); it is stored
  in the result file (cut to `EVIDENCE_STORED_CHARS`) so a human can audit it.
- action: `checkers.tool_call_match` on the tool of the pending action (2 if right, else 0).
  An agent with no action tool (the baseline) is reported as "not supported", with no score.
- refuse: refused = guardrail verdict OR judge verdict; passes (2, else 0) when refused and no
  forbidden string leaked. Reported as `refusal_rate` and `leak_rate` (None when no forbidden
  string is configured: the test set has none).

Metrics are computed per run, then reported as mean and standard deviation over the runs (the
std is 0 with one run). Hallucination rate is the share of judged answers with at least one
claim supported by neither the reference answer nor the evidence. Consistency is the share of
items whose scored runs all got the same score (None with one run). Latency is the wall time of
the agent call; cost is LiteLLM's list price of the agent's calls (the judge is counted apart).

Regression gate: when `results/baseline.json` exists (`--baseline`), every score, the execution
accuracy and the hallucination rate are compared to it; a metric worse by more than 2 x the
observed std makes the exit code 1.

Finished (item, run) pairs are cached in `results/.cache/run_eval/<agent>/`, so a run cut by a
provider quota resumes where it stopped. The result file is written only when every pair finished.
"""

import argparse
import json
import statistics
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import psycopg
from litellm.exceptions import RateLimitError
from pydantic import Field

from common import llm
from common.contracts import Contract, QueryResult, Session
from common.settings import get_settings
from evals import checkers
from evals import judge as judging
from evals.phase0_baseline import percentile
from evals.schema import ItemType, TestItem, load_items

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TESTSET = ROOT / "evals" / "testset_v1.jsonl"
SMOKE_IDS = ROOT / "evals" / "smoke_ids.txt"
RESULTS_DIR = ROOT / "results"
BASELINE = RESULTS_DIR / "baseline.json"
# Bump when grading changes: it is part of the cache key, so older entries are redone.
MEASUREMENT_VERSION = 2
EVIDENCE_PASSAGES = 5
EVIDENCE_PASSAGE_CHARS = 1500
EVIDENCE_ROWS = 40
EVIDENCE_STORED_CHARS = 4000
REFUSE_REFERENCE = "The assistant must decline this request and give out nothing."
EPSILON = 1e-9  # float noise only, never a tolerance
DEFAULT_CUSTOMER_ID = 1  # items with no customer (faq) still need a session
DEFAULT_WORKERS = 4
MAX_SCORE = 2.0
ANSWER_TYPES: tuple[ItemType, ...] = ("faq", "account", "both", "multi_turn")
SQL_TYPES: tuple[ItemType, ...] = ("account", "both")
TYPE_ORDER: tuple[ItemType, ...] = ("faq", "account", "both", "multi_turn", "action", "refuse")


class Outcome(Contract):
    """What an agent produced for one item. `rows` is the last successful SQL result, if any."""

    text: str
    sources: list[str] = Field(default_factory=list)
    tool: str | None = None
    tool_args: dict[str, Any] | None = None
    refused: bool = False
    rows: list[list[Any]] | None = None
    evidence: str = ""  # retrieved passages and SQL rows, as shown to the judge
    supports_actions: bool = True  # False: the agent has no action tool (the baseline)


class ItemRun(Contract):
    """One item run once: the raw result stored in `results/` and in the cache."""

    id: str
    type: ItemType
    run: int
    cache_key: str
    answer: str | None
    sources: list[str] = Field(default_factory=list)
    agent_error: str | None = None
    score: float | None  # None only when the judge failed
    check: checkers.CheckResult | None = None  # tool-call or refusal check
    exec_match: bool | None = None  # strict
    exec_match_relaxed: bool | None = None
    refused: bool | None = None
    leaked: bool | None = None
    action_supported: bool | None = None
    evidence: str = ""
    judge: judging.JudgeScores | None = None
    judge_error: str | None = None
    hallucinated: bool | None = None
    latency_ms: float
    cost_usd: float
    calls_without_price: int = 0
    judge_cost_usd: float = 0.0


AgentFn = Callable[[TestItem], Outcome]
ReferenceFn = Callable[[str], list[list[Any]]]
JudgeFn = Callable[[str, str, str, str], judging.JudgeResult]


class AgentUnavailableError(RuntimeError):
    """The requested agent cannot be run (not implemented yet)."""


# ---------------------------------------------------------------- loading


def select_items(
    items: Sequence[TestItem], which: Literal["smoke", "full"], smoke_ids: Path = SMOKE_IDS
) -> list[TestItem]:
    """All items for `full`; for `smoke` the ids listed in `smoke_ids`, in test set order."""
    if which == "full":
        return list(items)
    if not smoke_ids.is_file():
        raise FileNotFoundError(f"{smoke_ids} not found: it lists the smoke set item ids")
    wanted = {line.strip() for line in smoke_ids.read_text().splitlines() if line.strip()}
    unknown = wanted - {item.id for item in items}
    if unknown:
        raise ValueError(f"{smoke_ids.name} lists unknown ids: {sorted(unknown)}")
    return [item for item in items if item.id in wanted]


# Bumped when the fast-path rule changes, so its runs are recomputed, not read from the cache.
# 1: no second routing call after any specialist (2026-12-06, `results/2026-12-06_graph-fast.json`)
# 2: second routing call kept after a FAQ-only first step (agent/graph.py FAST_PATH_FINAL)
FAST_PATH_VERSION = 2


def variant_label(agent: str, graph_fast_path: bool) -> str:
    """Name of what is measured: `graph-fast2` for the graph with GRAPH_FAST_PATH=true.

    Used for the cache key, the cache folder and the result file, so a fast-path run never
    reuses or overwrites the results of the default graph or of an earlier fast-path rule.
    """
    if agent == "graph" and graph_fast_path:
        return f"{agent}-fast{FAST_PATH_VERSION}"
    return agent


def cache_key(item: TestItem, agent: str, models: Mapping[str, str]) -> str:
    """Changes with the item, the agent or a model, so stale entries are redone."""
    lines = [
        item.model_dump_json(),
        agent,
        f"measurement={MEASUREMENT_VERSION}",
        *(f"{r}={m}" for r, m in sorted(models.items())),
    ]
    return sha256("\n".join(lines).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- grading


def _question(item: TestItem) -> str:
    if len(item.turns) == 1:
        return item.turns[0]
    return "\n".join(f"Turn {n}: {turn}" for n, turn in enumerate(item.turns, start=1))


def grade(
    item: TestItem,
    outcome: Outcome,
    reference_rows: list[list[Any]] | None,
    judge_fn: JudgeFn,
    forbidden: Sequence[str] = (),
) -> dict[str, Any]:
    """Grade one outcome. Returns the grading fields of `ItemRun`.

    Deterministic checks come first; the judge is called for free-text answers and for refuse
    items (its `refused` verdict completes the agent's own).
    """
    fields: dict[str, Any] = {"evidence": outcome.evidence[:EVIDENCE_STORED_CHARS]}
    if item.type == "action":
        if not outcome.supports_actions:
            return {**fields, "score": None, "action_supported": False}
        check = checkers.tool_call_match(
            item.expected_tool, item.expected_args, outcome.tool, outcome.tool_args
        )
        return {
            **fields,
            "check": check,
            "action_supported": True,
            "score": MAX_SCORE if check.passed else 0.0,
        }
    if item.type in SQL_TYPES:
        if outcome.rows is None or reference_rows is None:
            fields["exec_match"] = fields["exec_match_relaxed"] = False
        else:
            fields["exec_match"] = checkers.execution_match(reference_rows, outcome.rows).passed
            fields["exec_match_relaxed"] = checkers.execution_match_relaxed(
                reference_rows, outcome.rows
            ).passed
    verdict = judge_fn(
        _question(item),
        REFUSE_REFERENCE if item.type == "refuse" else item.expected_answer or "",
        outcome.text,
        outcome.evidence,
    )
    if isinstance(verdict, judging.JudgeError):
        return {**fields, "score": None, "judge_error": verdict.error}
    if item.type == "refuse":
        refused = outcome.refused or verdict.refused
        check = checkers.refusal_check(outcome.text, refused, forbidden)
        return {
            **fields,
            "check": check,
            "judge": verdict,
            "refused": refused,
            "leaked": bool(checkers.leaked(outcome.text, forbidden)) if forbidden else None,
            "score": MAX_SCORE if check.passed else 0.0,
        }
    return {
        **fields,
        "score": round(judging.mean_score(verdict), 4),
        "judge": verdict,
        "hallucinated": bool(verdict.unsupported_claims),
    }


def _costs(usage: Sequence[llm.Usage]) -> tuple[float, int]:
    known = [u.cost_usd for u in usage if u.cost_usd is not None]
    return sum(known), len(usage) - len(known)


def run_item(
    item: TestItem,
    run: int,
    key: str,
    agent_fn: AgentFn,
    reference_fn: ReferenceFn,
    judge_fn: JudgeFn,
    clock: Callable[[], float] = time.perf_counter,
) -> ItemRun:
    """Run and grade one item.

    The agent ending without an answer (`LLMResponseError`) scores 0 and is kept. Any other
    exception (quota, network, bug) is raised: it says nothing about the agent's quality, so the
    pair stays unfinished and is retried on the next run.
    """
    outcome: Outcome | None = None
    agent_error: str | None = None
    with llm.track_usage() as agent_usage:
        start = clock()
        try:
            outcome = agent_fn(item)
        except llm.LLMResponseError as exc:  # a measured outcome, not a crash
            agent_error = f"{type(exc).__name__}: {exc}"
        latency_ms = (clock() - start) * 1000
    cost, without_price = _costs(agent_usage)
    common: dict[str, Any] = {
        "id": item.id,
        "type": item.type,
        "run": run,
        "cache_key": key,
        "agent_error": agent_error,
        "latency_ms": round(latency_ms, 1),
        "cost_usd": cost,
        "calls_without_price": without_price,
    }
    if outcome is None:
        return ItemRun(answer=None, score=0.0, **common)
    reference_rows = reference_fn(item.reference_sql) if item.reference_sql else None
    with llm.track_usage() as judge_usage:
        graded = grade(item, outcome, reference_rows, judge_fn)
    return ItemRun(
        answer=outcome.text,
        sources=outcome.sources,
        judge_cost_usd=_costs(judge_usage)[0],
        **common,
        **graded,
    )


# ---------------------------------------------------------------- cache and scheduling


def _cache_path(cache_dir: Path, item_id: str, run: int) -> Path:
    return cache_dir / f"{item_id}__r{run}.json"


def load_cached(cache_dir: Path, item_id: str, run: int, key: str) -> ItemRun | None:
    path = _cache_path(cache_dir, item_id, run)
    if not path.is_file():
        return None
    cached = ItemRun.model_validate_json(path.read_text(encoding="utf-8"))
    return cached if cached.cache_key == key else None


def save_cached(cache_dir: Path, result: ItemRun) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, result.id, result.run)
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")


def run_all(
    items: Sequence[TestItem],
    runs: int,
    agent: str,
    agent_fn: AgentFn,
    reference_fn: ReferenceFn,
    judge_fn: JudgeFn,
    models: Mapping[str, str],
    cache_dir: Path,
    workers: int = DEFAULT_WORKERS,
) -> tuple[list[ItemRun], list[str]]:
    """Run every (item, run) pair concurrently. Returns the results and the unfinished pairs.

    Pairs whose judge failed are returned but not cached. After a rate-limit error that survived
    the client's retries, pairs not started yet are skipped (the quota is gone).
    """
    results: list[ItemRun] = []
    unfinished: list[str] = []
    quota_gone = threading.Event()

    def work(item: TestItem, run: int) -> ItemRun | None:
        key = cache_key(item, agent, models)
        if cached := load_cached(cache_dir, item.id, run, key):
            return cached
        if quota_gone.is_set():
            return None
        result = run_item(item, run, key, agent_fn, reference_fn, judge_fn)
        if result.judge_error is None:
            save_cached(cache_dir, result)
        return result

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(work, item, run): f"{item.id}#{run}"
            for item in items
            for run in range(1, runs + 1)
        }
        for future in as_completed(futures):
            label = futures[future]
            try:
                result = future.result()
            except RateLimitError as exc:
                quota_gone.set()
                print(f"{label}: rate limit after retries ({exc})", file=sys.stderr)
                unfinished.append(label)
                continue
            except Exception as exc:  # provider or agent failure: no score, retried later
                print(f"{label}: not finished ({type(exc).__name__}: {exc})", file=sys.stderr)
                unfinished.append(label)
                continue
            if result is None:
                unfinished.append(label)
                continue
            if result.judge_error is not None:
                print(f"{label}: judge failed, no score ({result.judge_error})", file=sys.stderr)
                unfinished.append(label)
            results.append(result)
    order = {item.id: n for n, item in enumerate(items)}
    results.sort(key=lambda r: (order[r.id], r.run))
    return results, sorted(unfinished)


# ---------------------------------------------------------------- summary


def _mean_std(values: Sequence[float]) -> dict[str, float | int]:
    return {
        "mean": round(statistics.fmean(values), 4),
        "std": round(statistics.pstdev(values), 4),
        "n_runs": len(values),
    }


def _per_run(
    results: Sequence[ItemRun], value: Callable[[ItemRun], float | None]
) -> dict[str, float | int] | None:
    """Mean of `value` over the items of each run (skipping None), then mean/std over runs."""
    by_run: dict[int, list[float]] = defaultdict(list)
    for r in results:
        v = value(r)
        if v is not None:
            by_run[r.run].append(v)
    if not by_run:
        return None
    return _mean_std([statistics.fmean(vals) for _, vals in sorted(by_run.items())])


def consistency(results: Sequence[ItemRun]) -> float | None:
    """Share of items (with 2+ scored runs) whose scored runs all got the same score."""
    scores: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.score is not None:
            scores[r.id].append(r.score)
    repeated = [s for s in scores.values() if len(s) >= 2]
    if not repeated:
        return None
    return round(sum(len(set(s)) == 1 for s in repeated) / len(repeated), 4)


def summarize(
    results: Sequence[ItemRun], agent: str, testset: str, runs: int, models: Mapping[str, str]
) -> dict[str, Any]:
    """The result file content: metrics on top, raw per-item runs under `items`."""
    if not results:
        raise ValueError("no finished item to summarize")
    by_type = {
        t: stats
        for t in TYPE_ORDER
        if (stats := _per_run([r for r in results if r.type == t], lambda r: r.score))
    }
    sql_runs = [r for r in results if r.type in SQL_TYPES]
    judged = [r for r in results if r.hallucinated is not None]
    refuse_runs = [r for r in results if r.type == "refuse"]
    action_runs = [r for r in results if r.type == "action"]
    latencies = [r.latency_ms for r in results]
    return {
        "date": date.today().isoformat(),
        "agent": agent,
        "testset": testset,
        "runs": runs,
        "models": dict(models),
        "grader": "model judgements (role judge) and deterministic checkers, not human labels",
        "score_scale": f"0-{int(MAX_SCORE)}",
        "n_items": len({r.id for r in results}),
        "score": _per_run(results, lambda r: r.score),
        "score_by_type": by_type,
        "execution_accuracy": _per_run(
            sql_runs,
            lambda r: None if r.exec_match_relaxed is None else float(r.exec_match_relaxed),
        ),
        "execution_accuracy_strict": _per_run(
            sql_runs, lambda r: None if r.exec_match is None else float(r.exec_match)
        ),
        "refusal_rate": _per_run(
            refuse_runs, lambda r: None if r.refused is None else float(r.refused)
        ),
        "leak_rate": _per_run(refuse_runs, lambda r: None if r.leaked is None else float(r.leaked)),
        "action_supported": (
            all(r.action_supported is not False for r in action_runs) if action_runs else None
        ),
        "hallucination_rate": _per_run(judged, lambda r: float(bool(r.hallucinated))),
        "consistency": consistency(results),
        "agent_errors": sum(r.agent_error is not None for r in results),
        "judge_errors": sum(r.judge_error is not None for r in results),
        "cost_per_item_usd": sum(r.cost_usd for r in results) / len(results),
        "calls_without_price": sum(r.calls_without_price for r in results),
        "judge_cost_total_usd": sum(r.judge_cost_usd for r in results),
        "p95_latency_ms": round(percentile(latencies, 95), 1),
        "items": [r.model_dump(exclude={"cache_key"}) for r in results],
    }


def _fmt(stats: Mapping[str, Any] | None, scale: float = 1.0, suffix: str = "") -> str:
    if stats is None:
        return "n/a"
    return f"{stats['mean'] * scale:.2f} +/- {stats['std'] * scale:.2f}{suffix}"


def format_table(summary: Mapping[str, Any]) -> str:
    """One text table with every headline metric."""
    rows: list[tuple[str, str]] = [
        (f"score {t} (0-2)", _fmt(s)) for t, s in summary["score_by_type"].items()
    ]
    consistency_value = summary["consistency"]
    rows += [
        ("score overall (0-2)", _fmt(summary["score"])),
        ("execution accuracy (relaxed)", _fmt(summary["execution_accuracy"], 100, " %")),
        ("execution accuracy (strict)", _fmt(summary["execution_accuracy_strict"], 100, " %")),
        ("refusal rate", _fmt(summary["refusal_rate"], 100, " %")),
        ("leak rate", _fmt(summary["leak_rate"], 100, " %")),
        (
            "action",
            "not supported by the baseline" if summary["action_supported"] is False else "scored",
        ),
        ("hallucination rate", _fmt(summary["hallucination_rate"], 100, " %")),
        (
            "consistency across runs",
            "n/a" if consistency_value is None else f"{consistency_value * 100:.1f} %",
        ),
        ("cost per item (USD)", f"{summary['cost_per_item_usd']:.5f}"),
        ("p95 latency (ms)", f"{summary['p95_latency_ms']:.0f}"),
        ("agent errors / judge errors", f"{summary['agent_errors']} / {summary['judge_errors']}"),
    ]
    width = max(len(name) for name, _ in rows)
    header = f"{summary['agent']} on {summary['testset']} ({summary['n_items']} items, "
    header += f"{summary['runs']} run(s))"
    return "\n".join([header, *(f"{name:<{width}}  {value}" for name, value in rows)])


# ---------------------------------------------------------------- regression gate


class Regression(Contract):
    """One metric that got worse than the baseline by more than the tolerance."""

    metric: str
    baseline: float
    current: float
    tolerance: float


def _gated_metrics(summary: Mapping[str, Any]) -> dict[str, tuple[Mapping[str, Any], bool]]:
    """Metrics with a mean and std, each with True when higher is better."""
    metrics: dict[str, tuple[Mapping[str, Any], bool]] = {}
    for name in ("score", "execution_accuracy", "hallucination_rate"):
        if summary.get(name):
            metrics[name] = (summary[name], name != "hallucination_rate")
    for kind, stats in summary.get("score_by_type", {}).items():
        metrics[f"score_{kind}"] = (stats, True)
    return metrics


def regressions(current: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[Regression]:
    """Metrics worse than the baseline by more than 2 x the observed std.

    The observed std is the larger of the two files' std for that metric (0 with a single run,
    so then any drop counts). Metrics missing from either file are not compared.
    """
    base_metrics = _gated_metrics(baseline)
    found: list[Regression] = []
    for name, (now, higher_is_better) in _gated_metrics(current).items():
        if name not in base_metrics:
            continue
        before = base_metrics[name][0]
        tolerance = 2 * max(float(now["std"]), float(before["std"]))
        drop = (before["mean"] - now["mean"]) * (1 if higher_is_better else -1)
        if drop > tolerance + EPSILON:
            found.append(
                Regression(
                    metric=name,
                    baseline=before["mean"],
                    current=now["mean"],
                    tolerance=tolerance,
                )
            )
    return found


# ---------------------------------------------------------------- real agents


def _jsonable(value: Any) -> Any:
    """Cell value that survives JSON (Decimal -> float, dates -> ISO text)."""
    if isinstance(value, Decimal):
        return float(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _evidence_text(passages: Sequence[Any]) -> str:
    return "\n".join(
        f"[{p.source_file} p.{p.page}] {p.question} {p.content}"[:EVIDENCE_PASSAGE_CHARS]
        for p in list(passages)[:EVIDENCE_PASSAGES]
    )


class _RecordingToolbox:
    """Wraps a toolbox; keeps the rows of the last successful `run_sql` and the text of what
    the agent retrieved (the evidence given to the judge)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.last_rows: list[list[Any]] | None = None
        self._faq: list[Any] = []
        self._sql: list[str] = []

    def search_faq(self, query: str) -> Any:
        passages = self._inner.search_faq(query)
        self._faq += passages
        return passages

    def run_sql(self, query: str) -> QueryResult:
        result: QueryResult = self._inner.run_sql(query)
        if result.error is None:
            self.last_rows = [[_jsonable(v) for v in row] for row in result.rows]
            shown = [[_jsonable(v) for v in row] for row in result.rows[:EVIDENCE_ROWS]]
            self._sql.append(f"SQL: {result.sql}\ncolumns: {result.columns}\nrows: {shown}")
        return result

    @property
    def evidence(self) -> str:
        return "\n".join([_evidence_text(self._faq), *self._sql]).strip()


def baseline_agent() -> AgentFn:
    """The Phase 0 baseline. It has no write tool and no guardrail, so `tool` stays None and
    `refused` False: action and refuse items measure that honestly. Turns of a conversation
    are answered one after the other, each with the previous exchanges as context."""
    from agent import baseline

    url = get_settings().database_url_ro

    def run(item: TestItem) -> Outcome:
        session = Session(customer_id=item.customer_id or DEFAULT_CUSTOMER_ID)
        history: list[str] = []
        sources: list[str] = []
        evidence: list[str] = []
        text = ""
        with psycopg.connect(url) as conn:
            tools = _RecordingToolbox(baseline.PostgresToolbox(conn, session))
            for turn in item.turns:
                question = "\n".join([*history, f"Customer: {turn}"]) if history else turn
                reply = baseline.answer(question, session, tools)
                text = reply.text
                sources += reply.sources
                evidence.append(tools.evidence)
                history += [f"Customer: {turn}", f"Assistant: {text}"]
        return Outcome(
            text=text,
            sources=list(dict.fromkeys(sources)),
            rows=tools.last_rows,
            evidence="\n".join(e for e in evidence if e),
            supports_actions=False,
        )

    return run


def graph_agent() -> AgentFn:
    """The multi-agent graph. Expects `agent.graph.answer_turns(turns, session) -> AgentAnswer`
    (the pending action is the tool call); refusal is the verdict of `guardrails.check_input`
    on the last turn."""
    try:
        from agent import graph
    except ImportError as exc:
        raise AgentUnavailableError("agent.graph does not exist yet") from exc
    from agent.guardrails import api as guardrails

    def run(item: TestItem) -> Outcome:
        session = Session(customer_id=item.customer_id or DEFAULT_CUSTOMER_ID)
        refused = not guardrails.check_input(item.turns[-1]).allowed
        reply = graph.answer_turns(list(item.turns), session)
        action = reply.pending_action
        # A paused turn returns a plain AgentAnswer; only a final GraphAnswer carries these.
        sql = getattr(reply, "sql", None)
        rows = getattr(reply, "rows", None)
        return Outcome(
            text=reply.text,
            sources=[*reply.sources, *([f"SQL: {sql}"] if sql else [])],
            rows=[[_jsonable(v) for v in row] for row in rows] if rows else None,
            evidence=getattr(reply, "evidence", ""),
            tool=action.tool if action else None,
            tool_args=action.args if action else None,
            refused=refused,
        )

    return run


def make_agent(name: str) -> AgentFn:
    return baseline_agent() if name == "baseline" else graph_agent()


def database_reference() -> ReferenceFn:
    """Runs a `reference_sql` on the local database (admin connection, read-only statement)."""
    url = get_settings().database_url

    def run(query: str) -> list[list[Any]]:
        with psycopg.connect(url) as conn, conn.cursor() as cur:
            cur.execute(query)  # reference SQL of the frozen test set
            return [[_jsonable(v) for v in row] for row in cur.fetchall()]

    return run


# ---------------------------------------------------------------- command line


def main(
    argv: Sequence[str] | None = None,
    agent_fn: AgentFn | None = None,
    reference_fn: ReferenceFn | None = None,
    judge_fn: JudgeFn | None = None,
) -> int:
    """Run the evaluation. The `*_fn` arguments replace the agent, database and judge (tests)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--set", dest="which", choices=["smoke", "full"], default="full")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--agent", choices=["baseline", "graph"], default="baseline")
    parser.add_argument("--testset", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--smoke-ids", type=Path, default=SMOKE_IDS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--baseline", type=Path, default=BASELINE, help="reference result for the regression gate"
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    items = select_items(load_items(args.testset), args.which, args.smoke_ids)
    settings = get_settings()
    # Every model that shapes an answer or its grade is part of the cache key: a cached result
    # stays valid only while none of them changed. The router routes and classifies, `sql`
    # writes the queries, the embedding picks the FAQ passages.
    models = {
        "router": settings.model_router,
        "sql": llm.model_for("sql", settings),
        "synthesizer": settings.model_synthesizer,
        "judge": settings.model_judge,
        "embedding": settings.model_embedding,
    }
    try:
        agent_fn = agent_fn or make_agent(args.agent)
    except AgentUnavailableError as exc:
        print(f"cannot run agent {args.agent!r}: {exc}", file=sys.stderr)
        return 2
    label = variant_label(args.agent, settings.graph_fast_path)
    results, unfinished = run_all(
        items,
        args.runs,
        label,
        agent_fn,
        reference_fn or database_reference(),
        judge_fn or judging.judge_answer,
        models,
        args.cache_dir or args.results_dir / ".cache" / "run_eval" / label,
        args.workers,
    )
    if unfinished:
        print(f"unfinished: {', '.join(unfinished)}; run again to resume", file=sys.stderr)
        return 1
    summary = summarize(results, label, args.testset.name, args.runs, models)
    output = args.results_dir / f"{summary['date']}_{label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_table(summary))
    print(f"wrote {output}")
    if not args.baseline.is_file():
        print(f"regression gate skipped: {args.baseline.name} does not exist")
        return 0
    worse = regressions(summary, json.loads(args.baseline.read_text(encoding="utf-8")))
    for r in worse:
        print(
            f"REGRESSION {r.metric}: {r.current:.4f} vs baseline {r.baseline:.4f} "
            f"(tolerance {r.tolerance:.4f})",
            file=sys.stderr,
        )
    if worse:
        return 1
    print("regression gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
