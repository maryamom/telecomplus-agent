"""Execution accuracy of the unchanged text-to-SQL engine on the Chinook database.

Usage: `uv run python -m evals.second_db.run_accuracy [--check-only]`

1. Every reference SQL of `questions.jsonl` is run; questions whose reference does not run are
   dropped and listed in the output.
2. `answer_query_on` answers each remaining question with `context/chinook.yaml`.
3. A question is correct when the engine's rows equal the reference rows (same multiset of rows,
   numbers compared to 2 decimals, column names ignored, row order ignored unless the reference
   query is a top-N, in which case the same rows must be returned anyway).

Finished questions are cached in `results/second_db_cache.jsonl`, so a run cut by a provider quota
resumes where it stopped. A question that failed on a provider error is not cached and is retried.
Output: `results/second_db.json`.
"""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from common.contracts import QueryResult, Session
from common.settings import get_settings
from data.second_db.load_chinook import chinook_ro_url
from sql_engine.api import answer_query_on
from sql_engine.execute import ExecutionError, execute_sql

ROOT = Path(__file__).parents[2]
QUESTIONS_PATH = Path(__file__).parent / "questions.jsonl"
CONTEXT_PATH = ROOT / "context" / "chinook.yaml"
CACHE_PATH = ROOT / "results" / "second_db_cache.jsonl"
RESULT_PATH = ROOT / "results" / "second_db.json"
# Chinook has no authenticated customers: the context has no row filter, so this id is unused.
SESSION = Session(customer_id=1)
PROVIDER_ERROR_PREFIX = "generation failed"


class Question(BaseModel):
    id: str
    question: str
    reference_sql: str


def load_questions(path: Path = QUESTIONS_PATH) -> list[Question]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Question.model_validate_json(line) for line in lines if line.strip()]


def _normal(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, int | float | Decimal):
        return f"{float(value):.2f}"
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def normalise_rows(rows: Sequence[Sequence[Any]]) -> Counter[tuple[str, ...]]:
    """Rows as a multiset of tuples of strings, so order and numeric types do not matter."""
    return Counter(tuple(_normal(v) for v in row) for row in rows)


def rows_match(expected: Sequence[Sequence[Any]], actual: Sequence[Sequence[Any]]) -> bool:
    return normalise_rows(expected) == normalise_rows(actual)


def split_runnable(
    questions: list[Question], db_url: str
) -> tuple[list[tuple[Question, list[list[Any]]]], list[dict[str, str]]]:
    """Questions whose reference SQL runs (with its rows) and the ones that were dropped."""
    kept: list[tuple[Question, list[list[Any]]]] = []
    dropped: list[dict[str, str]] = []
    for q in questions:
        try:
            _, rows = execute_sql(q.reference_sql, db_url)
        except ExecutionError as exc:
            dropped.append({"id": q.id, "error": str(exc)})
            continue
        kept.append((q, rows))
    return kept, dropped


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    items = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {item["id"]: item for item in items}


def _append_cache(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")


def evaluate_one(
    question: Question, expected: list[list[Any]], result: QueryResult
) -> dict[str, Any]:
    correct = result.error is None and rows_match(expected, result.rows)
    return {
        "id": question.id,
        "question": question.question,
        "reference_sql": question.reference_sql,
        "generated_sql": result.sql,
        "correct": correct,
        "error": result.error,
        "expected_rows": expected[:5],
        "actual_rows": result.rows[:5],
    }


def is_provider_error(item: dict[str, Any]) -> bool:
    return str(item.get("error") or "").startswith(PROVIDER_ERROR_PREFIX)


def summarise(items: list[dict[str, Any]], dropped: list[dict[str, str]]) -> dict[str, Any]:
    correct = sum(1 for i in items if i["correct"])
    provider_errors = [i["id"] for i in items if is_provider_error(i)]
    return {
        "database": "chinook",
        "questions_written": len(items) + len(dropped),
        "questions_kept": len(items),
        "dropped": dropped,
        "correct": correct,
        "execution_accuracy": round(correct / len(items), 4) if items else None,
        "provider_errors": provider_errors,
        "context_file": str(CONTEXT_PATH.relative_to(ROOT)),
        "context_lines": len(CONTEXT_PATH.read_text(encoding="utf-8").splitlines()),
        "sql_engine_lines_changed": 0,
        "model_alias": "synthesizer",
        "model": get_settings().model_synthesizer,
        "items": items,
    }


def run(check_only: bool) -> dict[str, Any] | None:
    settings = get_settings()
    db_url = chinook_ro_url(settings.database_url_ro)
    kept, dropped = split_runnable(load_questions(), db_url)
    print(f"{len(kept)} reference queries run, {len(dropped)} dropped")
    for q, rows in kept:
        print(q.id, len(rows), rows[:5])
    for d in dropped:
        print("dropped", d["id"], d["error"])
    if check_only:
        return None

    cache = _load_cache(CACHE_PATH)
    items: list[dict[str, Any]] = []
    for q, expected in kept:
        item = cache.get(q.id)
        if item is None or item["reference_sql"] != q.reference_sql:
            result = answer_query_on(q.question, SESSION, CONTEXT_PATH, db_url)
            item = evaluate_one(q, expected, result)
            if not is_provider_error(item):
                _append_cache(CACHE_PATH, item)
        print(q.id, "OK" if item["correct"] else f"FAIL {item['error'] or ''}")
        items.append(item)
    summary = summarise(items, dropped)
    RESULT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
    print(f"execution accuracy: {summary['correct']}/{summary['questions_kept']}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Execution accuracy on the Chinook database.")
    parser.add_argument("--check-only", action="store_true", help="only run the reference SQL")
    run(parser.parse_args(argv).check_only)


if __name__ == "__main__":
    main()
