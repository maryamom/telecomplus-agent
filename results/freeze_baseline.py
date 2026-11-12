"""Freeze `results/baseline.json` from a finished baseline run (refuses to overwrite it).

Usage: `uv run python results/freeze_baseline.py results/2026-11-12_baseline.json`
Copies every metric (mean and std over the runs) from the run file, adds a seeded 95% bootstrap
interval of the overall score over the questions, and records the models.
No number is typed by hand.
"""

import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent / "baseline.json"
BOOTSTRAP_SAMPLES = 10_000
SEED = 0
# Owner decision (kit task file): reviewer role is groq/qwen/qwen3.8-27b; it grades nothing here.
REVIEWER_MODEL = "groq/qwen/qwen3.8-27b"
DROPPED = ("items",)


def bootstrap_ci(per_question: list[float], samples: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(per_question)
    means = sorted(statistics.fmean(rng.choices(per_question, k=n)) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def per_question_scores(items: list[dict]) -> list[float]:
    by_id: dict[str, list[float]] = defaultdict(list)
    for item in items:
        if item["score"] is not None:
            by_id[item["id"]].append(item["score"])
    return [statistics.fmean(v) for v in by_id.values()]


def freeze(run: dict, source: str) -> dict:
    scores = per_question_scores(run["items"])
    low, high = bootstrap_ci(scores, BOOTSTRAP_SAMPLES, SEED)
    out = {k: v for k, v in run.items() if k not in DROPPED}
    out["models"] = {**run["models"], "reviewer": REVIEWER_MODEL}
    out["overall_score"] = run["score"]["mean"]
    out["n_runs"] = run["runs"]
    out["score_ci95_questions"] = {
        "low": round(low, 4),
        "high": round(high, 4),
        "n_questions": len(scores),
        "samples": BOOTSTRAP_SAMPLES,
        "seed": SEED,
    }
    out["source_run"] = source
    return out


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} already exists: the baseline is frozen and never rewritten")
    run = json.loads(Path(sys.argv[1]).read_text())
    OUT.write_text(json.dumps(freeze(run, sys.argv[1]), indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
