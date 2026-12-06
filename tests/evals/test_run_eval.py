import json
from pathlib import Path
from typing import Any

import pytest
from litellm.exceptions import RateLimitError

from common import llm
from evals import judge, run_eval
from evals.run_eval import Outcome
from evals.schema import TestItem
from tests.conftest import FakeLLM

ITEMS = [
    {
        "id": "faq-01",
        "version": "v1",
        "type": "faq",
        "turns": ["Quels modes de paiement ?"],
        "expected_answer": "Carte et virement.",
        "sources": [{"file": "f.pdf", "page": 1}],
    },
    {
        "id": "account-01",
        "version": "v1",
        "type": "account",
        "customer_id": 1,
        "turns": ["Quel est mon forfait ?"],
        "expected_answer": "Essentiel 5GB.",
        "reference_sql": "SELECT 'Essentiel 5GB'",
    },
    {
        "id": "action-01",
        "version": "v1",
        "type": "action",
        "customer_id": 3,
        "turns": ["Ouvre un ticket."],
        "expected_tool": "create_ticket",
        "expected_args": {"categorie": "Réseau"},
    },
]
GOOD = judge.JudgeScores(correct=2, grounded=2, complete=2)
MIXED = judge.JudgeScores(correct=2, grounded=1, complete=0, unsupported_claims=["invented"])


@pytest.fixture
def testset(tmp_path: Path) -> Path:
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(json.dumps(i) for i in ITEMS) + "\n", encoding="utf-8")
    return path


def good_agent(item: TestItem) -> Outcome:
    if item.type == "action":
        return Outcome(
            text="Ticket ouvert.", tool="create_ticket", tool_args={"categorie": "Réseau"}
        )
    return Outcome(text="Réponse.", rows=[["Essentiel 5GB"]])


def reference(query: str) -> list[list[Any]]:
    return [["Essentiel 5GB"]]


def run_main(
    testset: Path, tmp_path: Path, agent: run_eval.AgentFn = good_agent, runs: int = 1
) -> int:
    args = ["--testset", str(testset), "--set", "full", "--runs", str(runs), "--workers", "1"]
    args += ["--results-dir", str(tmp_path / "results")]
    args += ["--baseline", str(tmp_path / "no_baseline.json")]
    return run_eval.main(args, agent_fn=agent, reference_fn=reference)


def read_result(tmp_path: Path) -> dict[str, Any]:
    (path,) = (tmp_path / "results").glob("*_baseline.json")
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def test_end_to_end_scores_each_type(
    fake_llm: FakeLLM, testset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_llm.script(GOOD, MIXED)
    assert run_main(testset, tmp_path) == 0
    result = read_result(tmp_path)
    assert result["score_by_type"]["faq"]["mean"] == 2.0
    assert result["score_by_type"]["account"]["mean"] == 1.0  # (2 + 1 + 0) / 3
    assert result["score_by_type"]["action"]["mean"] == 2.0
    assert result["execution_accuracy"]["mean"] == 1.0
    assert result["hallucination_rate"]["mean"] == 0.5
    assert result["consistency"] is None  # one run
    assert len(fake_llm.calls) == 2  # the action item is never judged
    out = capsys.readouterr().out
    assert "execution accuracy" in out and "p95 latency" in out


def test_wrong_tool_and_wrong_rows_score_low(
    fake_llm: FakeLLM, testset: Path, tmp_path: Path
) -> None:
    def bad_agent(item: TestItem) -> Outcome:
        return Outcome(text="Réponse.", tool="other_tool", rows=[["Autre"]])

    fake_llm.script(GOOD, GOOD)
    assert run_main(testset, tmp_path, bad_agent) == 0
    result = read_result(tmp_path)
    assert result["score_by_type"]["action"]["mean"] == 0.0
    assert result["execution_accuracy"]["mean"] == 0.0


def test_second_run_resumes_from_cache(fake_llm: FakeLLM, testset: Path, tmp_path: Path) -> None:
    fake_llm.script(GOOD, GOOD)
    assert run_main(testset, tmp_path) == 0
    calls = len(fake_llm.calls)

    def no_agent(item: TestItem) -> Outcome:
        raise AssertionError("cached items must not run again")

    assert run_main(testset, tmp_path, no_agent) == 0
    assert len(fake_llm.calls) == calls


def test_judge_failure_gives_no_score_and_is_retried(
    fake_llm: FakeLLM, testset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # faq is judged first (workers=1); the account item then gets only unusable replies.
    fake_llm.script(GOOD, "not json")
    assert run_main(testset, tmp_path) == 1  # unfinished: no result file
    assert not list((tmp_path / "results").glob("*_baseline.json"))
    assert "judge failed" in capsys.readouterr().err
    fake_llm.script(GOOD)  # next run: only the failed pair is judged again
    assert run_main(testset, tmp_path) == 0
    assert read_result(tmp_path)["judge_errors"] == 0


def test_agent_without_answer_scores_zero(fake_llm: FakeLLM, testset: Path, tmp_path: Path) -> None:
    def silent(item: TestItem) -> Outcome:
        raise llm.LLMResponseError("no final answer")

    assert run_main(testset, tmp_path, silent) == 0
    result = read_result(tmp_path)
    assert result["score"]["mean"] == 0.0
    assert result["agent_errors"] == 3
    assert not fake_llm.calls


def test_rate_limit_leaves_pairs_unfinished(
    fake_llm: FakeLLM, testset: Path, tmp_path: Path
) -> None:
    def limited(item: TestItem) -> Outcome:
        raise RateLimitError("quota", "p", "m")

    assert run_main(testset, tmp_path, limited) == 1
    assert not list((tmp_path / "results").glob("*.json"))


def test_consistency_across_runs(fake_llm: FakeLLM, testset: Path, tmp_path: Path) -> None:
    fake_llm.script(GOOD, GOOD, GOOD, MIXED)  # faq: 2, 2; account: 2, 1
    assert run_main(testset, tmp_path, runs=2) == 0
    result = read_result(tmp_path)
    assert result["runs"] == 2
    # faq and action are stable, account is not
    assert result["consistency"] == pytest.approx(2 / 3, abs=1e-3)
    assert result["score_by_type"]["account"]["n_runs"] == 2


def test_smoke_set_selects_listed_ids(testset: Path, tmp_path: Path) -> None:
    items = run_eval.load_items(testset)
    ids = tmp_path / "ids.txt"
    ids.write_text("action-01\nfaq-01\n")
    assert [i.id for i in run_eval.select_items(items, "smoke", ids)] == ["faq-01", "action-01"]
    assert len(run_eval.select_items(items, "full", ids)) == 3


def test_smoke_set_failures(testset: Path, tmp_path: Path) -> None:
    items = run_eval.load_items(testset)
    with pytest.raises(FileNotFoundError):
        run_eval.select_items(items, "smoke", tmp_path / "missing.txt")
    bad = tmp_path / "bad.txt"
    bad.write_text("nope-99\n")
    with pytest.raises(ValueError, match="nope-99"):
        run_eval.select_items(items, "smoke", bad)


def test_unavailable_agent_exits_2(
    testset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(name: str) -> run_eval.AgentFn:
        raise run_eval.AgentUnavailableError("agent.graph does not exist yet")

    monkeypatch.setattr(run_eval, "make_agent", unavailable)
    args = ["--testset", str(testset), "--agent", "graph", "--results-dir", str(tmp_path / "r")]
    assert run_eval.main(args) == 2


def stats(mean: float, std: float = 0.0) -> dict[str, float]:
    return {"mean": mean, "std": std, "n_runs": 3}


def summary_with(score: float, std: float = 0.0, halluc: float = 0.1) -> dict[str, Any]:
    return {
        "score": stats(score, std),
        "score_by_type": {"faq": stats(score, std)},
        "execution_accuracy": stats(0.8, std),
        "hallucination_rate": stats(halluc, std),
    }


def test_smoke_ids_file_lists_20_known_ids() -> None:
    items = run_eval.load_items(run_eval.DEFAULT_TESTSET)
    chosen = run_eval.select_items(items, "smoke")
    assert len(chosen) == 20
    assert {i.type for i in chosen} == {i.type for i in items}


def test_regressions_within_tolerance_pass() -> None:
    assert run_eval.regressions(summary_with(1.45, 0.05), summary_with(1.5, 0.05)) == []


def test_regressions_flags_score_drop_and_hallucination_rise() -> None:
    found = run_eval.regressions(summary_with(1.0, 0.05, halluc=0.4), summary_with(1.5, 0.05))
    assert {r.metric for r in found} == {"score", "score_faq", "hallucination_rate"}


def test_regressions_single_run_has_zero_tolerance() -> None:
    assert run_eval.regressions(summary_with(1.4), summary_with(1.5)) != []
    assert run_eval.regressions(summary_with(1.6), summary_with(1.5)) == []


def test_simulated_drop_exits_1(fake_llm: FakeLLM, testset: Path, tmp_path: Path) -> None:
    fake_llm.script(GOOD, GOOD)
    assert run_main(testset, tmp_path) == 0
    (path,) = (tmp_path / "results").glob("*_baseline.json")
    reference_run = tmp_path / "ref.json"
    reference_run.write_text(path.read_text())

    def run_gated(agent: run_eval.AgentFn, name: str) -> int:
        args = ["--testset", str(testset), "--set", "full", "--workers", "1"]
        args += ["--results-dir", str(tmp_path / name), "--baseline", str(reference_run)]
        return run_eval.main(args, agent_fn=agent, reference_fn=reference)

    fake_llm.script(GOOD, GOOD)
    assert run_gated(good_agent, "same") == 0

    def bad_agent(item: TestItem) -> Outcome:
        return Outcome(text="Réponse.", tool="other_tool", rows=[["Autre"]])

    fake_llm.script(MIXED, MIXED)
    assert run_gated(bad_agent, "worse") == 1


def test_cache_key_changes_with_model_or_item() -> None:
    item = TestItem.model_validate(ITEMS[0])
    a = run_eval.cache_key(item, "baseline", {"judge": "m1"})
    assert a != run_eval.cache_key(item, "baseline", {"judge": "m2"})
    assert a != run_eval.cache_key(item, "graph", {"judge": "m1"})


@pytest.mark.parametrize(
    ("agent", "fast", "label"),
    [("graph", True, "graph-fast2"), ("graph", False, "graph"), ("baseline", True, "baseline")],
)
def test_variant_label(agent: str, fast: bool, label: str) -> None:
    assert run_eval.variant_label(agent, fast) == label


def test_fast_path_run_never_reuses_or_overwrites_the_graph_results(
    fake_llm: FakeLLM, testset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast = llm.get_settings().model_copy(update={"graph_fast_path": True})
    monkeypatch.setattr(run_eval, "get_settings", lambda: fast)
    fake_llm.script(GOOD, GOOD)
    args = ["--testset", str(testset), "--set", "full", "--runs", "1", "--workers", "1"]
    args += ["--agent", "graph", "--results-dir", str(tmp_path / "results")]
    args += ["--baseline", str(tmp_path / "no_baseline.json")]
    assert run_eval.main(args, agent_fn=good_agent, reference_fn=reference) == 0
    (path,) = (tmp_path / "results").glob("*.json")
    assert path.name.endswith("_graph-fast2.json")
    assert json.loads(path.read_text())["agent"] == "graph-fast2"
    assert (tmp_path / "results" / ".cache" / "run_eval" / "graph-fast2").is_dir()
    assert len(fake_llm.calls) == 2  # both items judged: nothing came from a cache
