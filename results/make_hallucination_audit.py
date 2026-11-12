"""Write `results/hallucination_audit.md`: answers flagged as hallucinated, for a human read.

Usage: `uv run python -m results.make_hallucination_audit RESULT.json [--limit 15] [--out PATH]`

Each entry shows the question, the answer, the evidence the judge saw and the claims it flagged
as unsupported. The flags are model judgements; the point of the file is to let a person check
whether they are real hallucinations or correct facts the judge failed to match to the evidence.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from evals.schema import load_items

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TESTSET = ROOT / "evals" / "testset_v1.jsonl"
DEFAULT_OUT = ROOT / "results" / "hallucination_audit.md"


def flagged(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Items whose judge listed at least one unsupported claim."""
    return [i for i in result["items"] if i.get("hallucinated")]


def render(result: dict[str, Any], questions: dict[str, str], source: str, limit: int) -> str:
    items = flagged(result)
    judged = [i for i in result["items"] if i.get("hallucinated") is not None]
    lines = [
        "# Hallucination audit",
        "",
        f"Source: `{source}` (agent {result['agent']}, judge `{result['models'].get('judge')}`).",
        f"{len(items)} of {len(judged)} judged answers were flagged; "
        f"{min(limit, len(items))} shown. The flags are model judgements, not human labels.",
        "",
    ]
    for n, item in enumerate(items[:limit], start=1):
        claims = "\n".join(f"- {c}" for c in item["judge"]["unsupported_claims"])
        lines += [
            f"## {n}. {item['id']} (run {item['run']})",
            "",
            f"**Question:** {questions.get(item['id'], '?')}",
            "",
            f"**Answer:**\n\n{item['answer']}",
            "",
            f"**Evidence given to the judge:**\n\n```\n{item.get('evidence') or '(none)'}\n```",
            "",
            f"**Claims flagged as unsupported:**\n\n{claims}",
            "",
            "**Reader verdict (fill in):** real hallucination / correct fact missed by the judge",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("result", type=Path)
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--testset", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    questions = {i.id: " / ".join(i.turns) for i in load_items(args.testset)}
    args.out.write_text(render(result, questions, args.result.name, args.limit), encoding="utf-8")
    print(f"wrote {args.out} ({len(flagged(result))} flagged)")


if __name__ == "__main__":
    main()
