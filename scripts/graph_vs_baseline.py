"""Compare a baseline run and a graph run: `results/graph_vs_baseline.json`.

Usage: `uv run python -m scripts.graph_vs_baseline [--baseline results/<date>_baseline.json]
[--graph results/<date>_graph.json]` (default: the latest pair of the same date).

Every number is read from the two run files written by `evals/run_eval.py`; nothing is typed by
hand. The "shared tasks" score is the mean of the per-item judge scores over the items both agents
handle (every type except `action`, which the baseline does not support), over all runs.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "graph_vs_baseline.json"
SHARED_EXCLUDES = ("action",)


def _mean(stat: Any) -> float | None:
    return round(float(stat["mean"]), 4) if isinstance(stat, Mapping) else None


def shared_score(run: Mapping[str, Any]) -> tuple[float, int]:
    """Mean judge score over items of the shared types, and how many item-runs it averages."""
    scores = [
        float(i["score"])
        for i in run["items"]
        if i.get("type") not in SHARED_EXCLUDES and i.get("score") is not None
    ]
    if not scores:
        raise ValueError("no scored item of a shared type")
    return round(sum(scores) / len(scores), 4), len(scores)


def summary(run: Mapping[str, Any]) -> dict[str, Any]:
    shared, n = shared_score(run)
    return {
        "overall": _mean(run["score"]),
        "shared_tasks": shared,
        "shared_item_runs": n,
        "by_type": {t: _mean(s) for t, s in run["score_by_type"].items()},
        "execution_accuracy_relaxed": _mean(run.get("execution_accuracy")),
        "execution_accuracy_strict": _mean(run.get("execution_accuracy_strict")),
        "refusal_rate": _mean(run.get("refusal_rate")),
        "hallucination_rate": _mean(run.get("hallucination_rate")),
        "consistency": run.get("consistency"),
        "cost_per_item_usd": round(float(run["cost_per_item_usd"]), 6),
        "p95_latency_ms": round(float(run["p95_latency_ms"])),
        "agent_errors": run.get("agent_errors"),
        "action_supported": run.get("action_supported", False),
    }


def compare(baseline: Mapping[str, Any], graph: Mapping[str, Any]) -> dict[str, Any]:
    if baseline["agent"] != "baseline" or graph["agent"] != "graph":
        raise ValueError("expected a baseline run and a graph run")
    if baseline["models"] != graph["models"]:
        raise ValueError("the two runs used different models: not comparable")
    if baseline["testset"] != graph["testset"] or baseline["runs"] != graph["runs"]:
        raise ValueError("the two runs used different test sets or run counts")
    b, g = summary(baseline), summary(graph)
    return {
        "date": graph["date"],
        "testset": graph["testset"],
        "runs": graph["runs"],
        "n_items": graph["n_items"],
        "models": graph["models"],
        "grader": graph.get("grader"),
        "baseline": b,
        "graph": g,
        "delta_graph_minus_baseline": {
            k: round(g[k] - b[k], 4)
            for k in (
                "shared_tasks",
                "execution_accuracy_relaxed",
                "refusal_rate",
                "hallucination_rate",
                "cost_per_item_usd",
                "p95_latency_ms",
            )
            if isinstance(g[k], int | float) and isinstance(b[k], int | float)
        },
    }


def latest_pair(results: Path = RESULTS) -> tuple[Path, Path]:
    dates = sorted(
        p.name.removesuffix("_graph.json")
        for p in results.glob("20*_graph.json")
        if (results / p.name.replace("_graph", "_baseline")).exists()
    )
    if not dates:
        raise FileNotFoundError("no baseline/graph pair of the same date in results/")
    return results / f"{dates[-1]}_baseline.json", results / f"{dates[-1]}_graph.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.baseline is None or args.graph is None:
        args.baseline, args.graph = latest_pair()
    report = compare(
        json.loads(args.baseline.read_text(encoding="utf-8")),
        json.loads(args.graph.read_text(encoding="utf-8")),
    )
    report["sources"] = [str(p.relative_to(ROOT)) for p in (args.baseline, args.graph)]
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
