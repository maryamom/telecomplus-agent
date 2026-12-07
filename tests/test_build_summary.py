import json
import shutil
from pathlib import Path

import pytest

from scripts import build_summary as bs

ROOT = Path(__file__).resolve().parent.parent


def test_rounding_is_half_up() -> None:
    assert bs.pct(0.6375) == "63.8 %"
    assert bs.pct(0.95, 0) == "95 %"
    assert bs.sec(15881.5) == "15.9 s" and bs.sec(503.1) == "503 ms"


def test_committed_summary_matches_the_result_files(tmp_path: Path) -> None:
    """docs/SUMMARY.md is exactly what the script writes from results/."""
    summary = tmp_path / "s.md"
    assert bs.main(["--summary", str(summary)]) == 0
    assert summary.read_text() == (ROOT / "docs" / "SUMMARY.md").read_text()


def test_numbers_come_from_the_files(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results", results, ignore=shutil.ignore_patterns(".cache"))
    final = json.loads((results / "load_test_fast2.json").read_text())
    final["p95_ms"] = 4321
    (results / "load_test_fast2.json").write_text(json.dumps(final))
    summary = tmp_path / "s.md"
    assert bs.main(["--results-dir", str(results), "--summary", str(summary)]) == 0
    assert "**4.3 s**" in summary.read_text()


def test_cache_hit_rate_from_step_counts() -> None:
    v = bs.collect()
    n = v.steps["by_step"]
    assert v.cache_hit_rate == pytest.approx(1 - n["llm.embedding"]["n"] / n["search_faq"]["n"])


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    assert bs.main(["--results-dir", str(tmp_path), "--summary", str(tmp_path / "s")]) == 1


def test_summary_says_simulated_and_model_judgement() -> None:
    text = (ROOT / "docs" / "SUMMARY.md").read_text()
    assert "simulated users" in text and "model judgement" in text
    assert "human labels" in text  # only in "not human labels"
