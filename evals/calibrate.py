"""Calibrate the judge against the reviewer model.

Usage: `uv run python -m evals.calibrate --run results/<date>_baseline.json`

Picks 30 judged answers from a run (one run per item, balanced across item types), has the
`reviewer` role label them with the same rubric as the judge, WITHOUT seeing the judge's scores,
and writes the labels to `evals/reviewer_labels.jsonl`. Percent agreement and Cohen's kappa between
judge and reviewer, per criterion, go to `results/calibration.json`. Both are model judgements:
these are reviewer labels, not human labels. Labels already in the file are reused, so a run cut
by a provider quota resumes.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from common import llm
from common.contracts import Contract
from common.settings import get_settings
from evals.judge import JudgeScores, build_prompt
from evals.schema import ItemType, TestItem, load_items

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TESTSET = ROOT / "evals" / "testset_v1.jsonl"
DEFAULT_LABELS = ROOT / "evals" / "reviewer_labels.jsonl"
DEFAULT_OUTPUT = ROOT / "results" / "calibration.json"
SAMPLE_SIZE = 30
SEED = 20260101
CRITERIA = ("correct", "grounded", "complete")
JUDGED_TYPES: tuple[ItemType, ...] = ("faq", "account", "both", "multi_turn")

ReviewerFn = Callable[[str], JudgeScores]


class Sample(Contract):
    """One answer to label: what the reviewer sees, plus the judge's scores kept apart."""

    id: str
    type: ItemType
    run: int
    question: str
    reference: str
    answer: str
    evidence: str
    judge: JudgeScores


class ReviewerLabel(Contract):
    """The reviewer's blind rubric scores for one answer."""

    id: str
    type: ItemType
    run: int
    reviewer_model: str
    correct: int
    grounded: int
    complete: int
    unsupported_claims: list[str]


def _question(item: TestItem) -> str:
    if len(item.turns) == 1:
        return item.turns[0]
    return "\n".join(f"Turn {n}: {turn}" for n, turn in enumerate(item.turns, start=1))


def build_samples(run_file: Mapping[str, Any], items: Sequence[TestItem]) -> list[Sample]:
    """Every judged answer of the first scored run of each item."""
    by_id = {i.id: i for i in items}
    chosen: dict[str, Sample] = {}
    for raw in sorted(run_file["items"], key=lambda r: (r["id"], r["run"])):
        item = by_id.get(raw["id"])
        if item is None or raw["id"] in chosen or not raw.get("judge") or raw["answer"] is None:
            continue
        chosen[raw["id"]] = Sample(
            id=raw["id"],
            type=item.type,
            run=raw["run"],
            question=_question(item),
            reference=item.expected_answer or "",
            answer=raw["answer"],
            evidence="\n".join(raw.get("sources", [])),
            judge=JudgeScores.model_validate(raw["judge"]),
        )
    return list(chosen.values())


def select_sample(
    samples: Sequence[Sample], n: int = SAMPLE_SIZE, seed: int = SEED
) -> list[Sample]:
    """`n` samples spread as evenly as possible over the types (round robin, seeded shuffle)."""
    if len(samples) < n:
        raise ValueError(f"only {len(samples)} judged answers available, {n} needed")
    rng = random.Random(seed)
    pools: dict[str, list[Sample]] = defaultdict(list)
    for s in sorted(samples, key=lambda s: s.id):
        pools[s.type].append(s)
    for pool in pools.values():
        rng.shuffle(pool)
    picked: list[Sample] = []
    order = [t for t in JUDGED_TYPES if t in pools]
    while len(picked) < n:
        for t in order:
            if pools[t] and len(picked) < n:
                picked.append(pools[t].pop())
    return sorted(picked, key=lambda s: s.id)


def blind_prompt(sample: Sample) -> str:
    """The reviewer prompt: same rubric as the judge, no judge score anywhere."""
    return build_prompt(sample.question, sample.reference, sample.answer, sample.evidence)


def reviewer_scores(prompt: str) -> JudgeScores:
    return llm.complete("reviewer", [{"role": "user", "content": prompt}], JudgeScores)


def load_labels(path: Path) -> dict[str, ReviewerLabel]:
    if not path.is_file():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    labels = [ReviewerLabel.model_validate_json(line) for line in lines if line.strip()]
    return {label.id: label for label in labels}


def collect_labels(
    samples: Sequence[Sample],
    labels_path: Path,
    reviewer_model: str,
    reviewer: ReviewerFn = reviewer_scores,
) -> tuple[list[ReviewerLabel], dict[str, str]]:
    """Label every sample not yet labeled. Failures are returned, never turned into a label."""
    labels = load_labels(labels_path)
    errors: dict[str, str] = {}
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    for s in samples:
        if s.id in labels:
            continue
        try:
            scores = reviewer(blind_prompt(s))
        except Exception as exc:
            errors[s.id] = f"{type(exc).__name__}: {exc}"
            continue
        label = ReviewerLabel(
            id=s.id,
            type=s.type,
            run=s.run,
            reviewer_model=reviewer_model,
            correct=scores.correct,
            grounded=scores.grounded,
            complete=scores.complete,
            unsupported_claims=scores.unsupported_claims,
        )
        labels[s.id] = label
        with labels_path.open("a", encoding="utf-8") as f:
            f.write(label.model_dump_json() + "\n")
    wanted = sorted(s.id for s in samples)
    return [labels[i] for i in wanted if i in labels], errors


def percent_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty lists of the same length")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Cohen's kappa; None when chance agreement is 1 (both raters use one same category)."""
    n = len(a)
    observed = percent_agreement(a, b)
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def agreement_report(
    samples: Sequence[Sample], labels: Sequence[ReviewerLabel]
) -> dict[str, dict[str, float | int | None]]:
    judge_by_id = {s.id: s.judge for s in samples}
    pairs = [(judge_by_id[label.id], label) for label in labels]
    report: dict[str, dict[str, float | int | None]] = {}
    for criterion in CRITERIA:
        j = [getattr(judge, criterion) for judge, _ in pairs]
        r = [getattr(label, criterion) for _, label in pairs]
        report[criterion] = {
            "n": len(pairs),
            "percent_agreement": percent_agreement(j, r),
            "cohen_kappa": cohen_kappa(j, r),
        }
    return report


def main(argv: Sequence[str] | None = None, reviewer: ReviewerFn = reviewer_scores) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--run", type=Path, required=True, help="result file of a run_eval run")
    parser.add_argument("--testset", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n", type=int, default=SAMPLE_SIZE)
    args = parser.parse_args(argv)

    run_file = json.loads(args.run.read_text(encoding="utf-8"))
    samples = select_sample(build_samples(run_file, load_items(args.testset)), args.n)
    settings = get_settings()
    labels, errors = collect_labels(samples, args.labels, settings.model_reviewer, reviewer)
    if errors:
        for item_id, message in errors.items():
            print(f"reviewer failed on {item_id}: {message}", file=sys.stderr)
        print("incomplete: run again to resume", file=sys.stderr)
        return 1
    criteria = agreement_report(samples, labels)
    report = {
        "run_file": args.run.name,
        "testset": args.testset.name,
        "judge_model": settings.model_judge,
        "reviewer_model": settings.model_reviewer,
        "grader": "reviewer labels (model judgements), not human labels",
        "n": len(labels),
        "items_by_type": dict(Counter(s.type for s in samples)),
        "criteria": criteria,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for criterion, stats in criteria.items():
        print(f"{criterion}: {stats}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
