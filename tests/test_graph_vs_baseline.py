import json
from pathlib import Path
from typing import Any

import pytest

from scripts import graph_vs_baseline as gvb

MODELS = {"synthesizer": "m", "judge": "j"}


def run(agent: str, items: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    stat = {"mean": 1.0, "std": 0.0, "n_runs": 1}
    return {
        "date": "2026-12-06",
        "agent": agent,
        "testset": "t.jsonl",
        "runs": 1,
        "n_items": len(items),
        "models": MODELS,
        "score": stat,
        "score_by_type": {"faq": stat},
        "execution_accuracy": {"mean": 0.5, "std": 0, "n_runs": 1},
        "refusal_rate": stat,
        "hallucination_rate": {"mean": 0.1, "std": 0, "n_runs": 1},
        "consistency": 0.8,
        "cost_per_item_usd": 0.0002,
        "p95_latency_ms": 8000.4,
        "items": items,
        **extra,
    }


def test_shared_score_excludes_action_items() -> None:
    items = [
        {"type": "faq", "score": 2.0},
        {"type": "account", "score": 1.0},
        {"type": "action", "score": 0.0},
        {"type": "faq", "score": None},
    ]
    assert gvb.shared_score(run("graph", items)) == (1.5, 2)


def test_compare_reports_deltas() -> None:
    b = run("baseline", [{"type": "faq", "score": 1.0}])
    g = run(
        "graph",
        [{"type": "faq", "score": 2.0}],
        execution_accuracy={"mean": 0.9, "std": 0, "n_runs": 1},
    )
    report = gvb.compare(b, g)
    assert report["baseline"]["shared_tasks"] == 1.0 and report["graph"]["shared_tasks"] == 2.0
    assert report["delta_graph_minus_baseline"]["shared_tasks"] == 1.0
    assert report["delta_graph_minus_baseline"]["execution_accuracy_relaxed"] == 0.4


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"models": {"synthesizer": "other"}}, "different models"),
        ({"runs": 5}, "different test sets"),
        ({"agent": "baseline"}, "expected a baseline run and a graph run"),
    ],
)
def test_runs_that_are_not_comparable_are_refused(change: dict[str, Any], message: str) -> None:
    b = run("baseline", [{"type": "faq", "score": 1.0}])
    g = {**run("graph", [{"type": "faq", "score": 1.0}]), **change}
    with pytest.raises(ValueError, match=message):
        gvb.compare(b, g)


def test_latest_pair_needs_both_files(tmp_path: Path) -> None:
    (tmp_path / "2026-12-05_graph.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        gvb.latest_pair(tmp_path)
    (tmp_path / "2026-12-05_baseline.json").write_text("{}")
    (tmp_path / "2026-12-06_graph.json").write_text("{}")
    assert gvb.latest_pair(tmp_path)[1].name == "2026-12-05_graph.json"


def test_committed_comparison_matches_the_committed_runs() -> None:
    # results/graph_vs_baseline.json must be what the script produces from the run files it names.
    committed = json.loads(gvb.OUTPUT.read_text(encoding="utf-8"))
    b, g = (json.loads((gvb.ROOT / p).read_text(encoding="utf-8")) for p in committed["sources"])
    fresh = gvb.compare(b, g)
    committed.pop("sources")
    assert committed == fresh
