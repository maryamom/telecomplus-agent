import json
from pathlib import Path
from typing import Any

import pytest

from evals import calibrate
from evals.judge import JudgeScores
from evals.schema import TestItem
from tests.conftest import FakeLLM


def item(i: int, type_: str) -> TestItem:
    extra: dict[str, Any] = (
        {"sources": [{"file": "f.pdf", "page": 1}]}
        if type_ == "faq"
        else {"customer_id": 1, "reference_sql": "select 1"}
    )
    return TestItem.model_validate(
        {"id": f"i{i}", "version": "v1", "type": type_, "turns": ["q?"], "expected_answer": "ref"}
        | extra
    )


def raw(i: int, run: int = 0) -> dict[str, Any]:
    return {
        "id": f"i{i}",
        "run": run,
        "answer": f"a{i}",
        "sources": [],
        "judge": {"correct": 2, "grounded": 2, "complete": 2, "unsupported_claims": []},
    }


def fixture(n: int = 8) -> tuple[dict[str, Any], list[TestItem]]:
    items = [item(i, "faq" if i % 2 else "account") for i in range(n)]
    return {"items": [raw(i) for i in range(n)]}, items


def test_kappa_perfect_and_chance() -> None:
    assert calibrate.cohen_kappa([0, 1, 2, 1], [0, 1, 2, 1]) == 1.0
    assert calibrate.cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1]) == 0.0
    assert calibrate.percent_agreement([0, 0, 1, 1], [0, 1, 0, 1]) == 0.5


def test_kappa_undefined_when_one_category() -> None:
    assert calibrate.cohen_kappa([2, 2, 2], [2, 2, 2]) is None


def test_agreement_needs_same_length() -> None:
    with pytest.raises(ValueError):
        calibrate.percent_agreement([1], [1, 2])


def test_selection_is_balanced_and_deterministic() -> None:
    run_file, items = fixture(8)
    samples = calibrate.build_samples(run_file, items)
    picked = calibrate.select_sample(samples, 4)
    assert sorted(s.type for s in picked) == ["account", "account", "faq", "faq"]
    assert picked == calibrate.select_sample(samples, 4)


def test_selection_fails_when_too_few() -> None:
    run_file, items = fixture(3)
    with pytest.raises(ValueError, match="needed"):
        calibrate.select_sample(calibrate.build_samples(run_file, items), 4)


def test_unjudged_and_extra_runs_are_left_out() -> None:
    run_file, items = fixture(2)
    run_file["items"] += [raw(0, run=1)]
    run_file["items"][1]["judge"] = None
    samples = calibrate.build_samples(run_file, items)
    assert [(s.id, s.run) for s in samples] == [("i0", 0)]


def test_prompt_is_blind() -> None:
    run_file, items = fixture(1)
    run_file["items"][0]["judge"]["unsupported_claims"] = ["SECRETCLAIM"]
    (sample,) = calibrate.build_samples(run_file, items)
    prompt = calibrate.blind_prompt(sample)
    assert "SECRETCLAIM" not in prompt
    assert "a0" in prompt and "ref" in prompt


def test_main_end_to_end_and_resume(fake_llm: FakeLLM, tmp_path: Path) -> None:
    run_file, items = fixture(4)
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(run_file))
    testset = tmp_path / "set.jsonl"
    testset.write_text("\n".join(i.model_dump_json() for i in items) + "\n")
    labels, out = tmp_path / "labels.jsonl", tmp_path / "cal.json"
    argv = [
        *("--run", str(run_path)),
        *("--testset", str(testset)),
        *("--labels", str(labels)),
        *("--output", str(out)),
        *("--n", "4"),
    ]
    fake_llm.script(*[JudgeScores(correct=2, grounded=2, complete=1)] * 4)
    assert calibrate.main(argv) == 0
    report = json.loads(out.read_text())
    assert report["n"] == 4
    assert report["criteria"]["correct"]["percent_agreement"] == 1.0
    assert report["criteria"]["complete"]["percent_agreement"] == 0.0
    assert len(labels.read_text().splitlines()) == 4
    # second call needs no reviewer answer: all labels are reused
    assert calibrate.main(argv) == 0


def test_reviewer_failure_gives_no_label(fake_llm: FakeLLM, tmp_path: Path) -> None:
    run_file, items = fixture(2)
    samples = calibrate.build_samples(run_file, items)
    fake_llm.script("not json", JudgeScores(correct=1, grounded=1, complete=1))
    labels, errors = calibrate.collect_labels(samples, tmp_path / "l.jsonl", "m")
    assert list(errors) == ["i0"]
    assert [label.id for label in labels] == ["i1"]
