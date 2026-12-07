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


def test_committed_outputs_match_the_result_files(tmp_path: Path) -> None:
    """docs/SUMMARY.md and docs/CV_BULLETS.md are exactly what the script writes."""
    summary, cv = tmp_path / "s.md", tmp_path / "c.md"
    assert bs.main(["--summary", str(summary), "--cv", str(cv)]) == 0
    assert summary.read_text() == (ROOT / "docs" / "SUMMARY.md").read_text()
    assert cv.read_text() == (ROOT / "docs" / "CV_BULLETS.md").read_text()


def test_numbers_come_from_the_files(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(ROOT / "results", results, ignore=shutil.ignore_patterns(".cache"))
    final = json.loads((results / "load_test_fast2.json").read_text())
    final["p95_ms"] = 4321
    (results / "load_test_fast2.json").write_text(json.dumps(final))
    cv = tmp_path / "c.md"
    assert (
        bs.main(
            ["--results-dir", str(results), "--summary", str(tmp_path / "s.md"), "--cv", str(cv)]
        )
        == 0
    )
    assert "à 4 s sous" in cv.read_text()


def test_cache_hit_rate_from_step_counts() -> None:
    v = bs.collect()
    n = v.steps["by_step"]
    assert v.cache_hit_rate == pytest.approx(1 - n["llm.embedding"]["n"] / n["search_faq"]["n"])


def test_missing_file_is_an_error(tmp_path: Path) -> None:
    assert (
        bs.main(
            [
                "--results-dir",
                str(tmp_path),
                "--summary",
                str(tmp_path / "s"),
                "--cv",
                str(tmp_path / "c"),
            ]
        )
        == 1
    )


def test_bullets_say_simulated_and_model_judgement() -> None:
    text = (ROOT / "docs" / "CV_BULLETS.md").read_text()
    assert "simulés" in text and "simulated users" in text
    assert "human" not in text.lower().replace("human approval", "")
