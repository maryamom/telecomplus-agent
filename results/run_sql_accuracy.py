"""Execution accuracy of the text-to-SQL engine alone on the SQL questions of testset_v1.

Usage: `uv run python results/run_sql_accuracy.py`

Questions: every `account` and `both` item of `evals/testset_v1.jsonl`. Each is answered by
`sql_engine.api.answer_query` (session customer id = the item's customer id) with
`context/telecomplus.yaml`; the rows are compared with the rows of `reference_sql`
with two checkers: strict (`execution_match`, identical result sets) and relaxed
(`execution_match_relaxed`, every reference column present, extra columns ignored; headline).
Finished questions are cached in
`results/sql_accuracy_cache.jsonl`; a provider error is not cached and the run stops without
writing `results/sql_accuracy.json`. Output: `results/sql_accuracy.json`.
"""

import json
import sys
from pathlib import Path
from typing import Any

import psycopg

from common.contracts import Session
from common.settings import get_settings
from evals import checkers
from evals.run_eval import _jsonable
from evals.schema import load_items
from sql_engine.api import answer_query

ROOT = Path(__file__).resolve().parent.parent
TESTSET = ROOT / "evals" / "testset_v1.jsonl"
CONTEXT = ROOT / "context" / "telecomplus.yaml"
CACHE = ROOT / "results" / "sql_accuracy_cache.jsonl"
OUTPUT = ROOT / "results" / "sql_accuracy.json"
PROVIDER_ERROR_PREFIX = "generation failed"


def reference_rows(query: str) -> list[list[Any]]:
    with psycopg.connect(get_settings().database_url) as conn, conn.cursor() as cur:
        cur.execute(query)  # reference SQL of the frozen test set
        return [[_jsonable(v) for v in row] for row in cur.fetchall()]


def load_cache() -> dict[str, dict[str, Any]]:
    if not CACHE.exists():
        return {}
    lines = CACHE.read_text(encoding="utf-8").splitlines()
    return {d["id"]: d for d in (json.loads(line) for line in lines if line)}


def main() -> int:
    items = [i for i in load_items(TESTSET) if i.type in ("account", "both")]
    cache = load_cache()
    details: list[dict[str, Any]] = []
    blocked: list[str] = []
    for item in items:
        assert item.reference_sql is not None and item.customer_id is not None
        done = cache.get(item.id)
        if (
            done is None
            or done["reference_sql"] != item.reference_sql
            or "correct_relaxed" not in done
        ):
            expected = reference_rows(item.reference_sql)
            result = answer_query(item.turns[0], Session(customer_id=item.customer_id), CONTEXT)
            error = result.error
            failed = checkers.CheckResult(passed=False, detail=error or "")
            strict = failed if error else checkers.execution_match(expected, result.rows)
            relaxed = failed if error else checkers.execution_match_relaxed(expected, result.rows)
            done = {
                "id": item.id,
                "type": item.type,
                "question": item.turns[0],
                "customer_id": item.customer_id,
                "reference_sql": item.reference_sql,
                "generated_sql": result.sql,
                "correct_strict": strict.passed,
                "correct_relaxed": relaxed.passed,
                "error": error,
                "detail_strict": strict.detail,
                "detail_relaxed": relaxed.detail,
                "expected_rows": expected[:5],
                "actual_rows": [[_jsonable(v) for v in row] for row in result.rows[:5]],
            }
            if str(error or "").startswith(PROVIDER_ERROR_PREFIX):
                blocked.append(item.id)
            else:
                with CACHE.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(done, ensure_ascii=False, default=str) + "\n")
        verdict = (
            "OK" if done["correct_relaxed"] else f"FAIL {done['error'] or done['detail_relaxed']}"
        )
        print(done["id"], verdict, "(strict ok)" if done["correct_strict"] else "(strict fail)")
        details.append(done)
    if blocked:
        print(f"provider errors on {blocked}; rerun to resume, nothing written", file=sys.stderr)
        return 1
    n = len(details)
    relaxed = sum(1 for d in details if d["correct_relaxed"])
    strict = sum(1 for d in details if d["correct_strict"])
    by_type = {
        t: {
            "n": sum(1 for d in details if d["type"] == t),
            "correct_relaxed": sum(1 for d in details if d["type"] == t and d["correct_relaxed"]),
            "correct_strict": sum(1 for d in details if d["type"] == t and d["correct_strict"]),
        }
        for t in ("account", "both")
    }
    summary = {
        "testset": TESTSET.name,
        "context_file": str(CONTEXT.relative_to(ROOT)),
        "model_alias": "synthesizer",
        "model": get_settings().model_synthesizer,
        "n_questions": n,
        "correct_relaxed": relaxed,
        "correct_strict": strict,
        "execution_accuracy": round(relaxed / n, 4),
        "execution_accuracy_strict": round(strict / n, 4),
        "by_type": by_type,
        "items": details,
    }
    OUTPUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n")
    print(f"execution accuracy: relaxed {relaxed}/{n}, strict {strict}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
