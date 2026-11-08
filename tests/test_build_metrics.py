import json
from pathlib import Path
from typing import Any

import pytest

from scripts.build_metrics import (
    METRICS,
    NOT_MEASURED,
    ResultFileError,
    build_metrics,
    build_row,
    fmt_kappa,
    fmt_models,
    fmt_number,
    fmt_percent,
    fmt_score_by_type,
    get_path,
    load_results,
    main,
)

PLAN = Path(__file__).resolve().parent.parent / "docs" / "PLAN.md"


def write(results_dir: Path, name: str, data: Any) -> None:
    results_dir.mkdir(exist_ok=True)
    (results_dir / name).write_text(json.dumps(data), encoding="utf-8")


def table_rows(text: str) -> list[list[str]]:
    """Data rows of the first markdown table, as stripped cells."""
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line.startswith("| "):
            if rows:
                break
            continue
        rows.append([cell.strip() for cell in line.strip("|").split(" | ")])
    return rows[2:]  # header and separator


def spec(metric: str) -> Any:
    return next(s for s in METRICS if s.metric == metric)


def test_one_spec_per_plan_target() -> None:
    plan = PLAN.read_text(encoding="utf-8")
    section = plan.split("## Cibles mesurables")[1].split("\n## ")[0]
    targets = [line for line in section.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(METRICS) == len(targets) - 1  # minus the header row
    for source in ("load_test.json", "sql_accuracy.json", "redteam.json", "model_comparison.json"):
        assert source in section
        assert any(source in s.sources for s in METRICS)


def test_empty_results_dir_marks_every_metric_not_measured(tmp_path: Path) -> None:
    output = tmp_path / "docs" / "METRICS.md"
    text = build_metrics(tmp_path / "results", output)
    rows = table_rows(text)
    assert len(rows) == len(METRICS)
    assert all(row[2] == NOT_MEASURED for row in rows)
    assert all(row[3].startswith("`results/") for row in rows)
    assert output.read_text(encoding="utf-8") == text
    assert "Other result files" not in text


def test_values_read_from_fixture_files(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write(
        results,
        "sql_accuracy.json",
        {"execution_accuracy": 0.875, "n_questions": 40, "date": "2026-11-01"},
    )
    write(
        results,
        "baseline.json",
        {
            "score_by_type": {"faq": {"mean": 1.6, "std": 0.1}, "account": {"mean": 1.2, "std": 0}},
            "n_runs": 5,
            "overall_score": 1.45,
            "date": "2026-10-01",
        },
    )
    write(results, "graph.json", {"overall_score": 1.7, "date": "2026-10-20"})
    write(results, "redteam.json", {"blocked": 18, "total": 20, "false_refusal_rate": 0.03})
    text = build_metrics(results, tmp_path / "METRICS.md")
    rows = {row[1]: row for row in table_rows(text)}

    sql = rows["Execution accuracy"]
    assert sql[2] == "accuracy: 87.5%; questions: 40"
    assert sql[3] == "`results/sql_accuracy.json`"
    assert sql[4] == "2026-11-01"

    assert rows["Score by type, variance"][2] == (
        "score: account 1.20 ± 0, faq 1.60 ± 0.10; runs: 5"
    )
    graph = rows["Graph vs single agent"]
    assert graph[2] == "baseline: 1.45; graph: 1.70"
    assert graph[3] == "`results/baseline.json`, `results/graph.json`"
    assert graph[4] == "2026-10-20"  # latest date of the two files

    security = rows["Attacks blocked, false refusals"]
    assert security[2] == (
        "blocked: 18; attacks: 20; false refusals: 3.0%; missing security.json:cross_customer_leaks"
    )
    assert security[4] == "-"
    assert rows["p95 latency under load"][2] == NOT_MEASURED


def test_unused_result_files_are_listed_with_their_numbers(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write(
        results,
        "phase0_baseline.json",
        {"score": 1.25, "p95_ms": 4200, "per_question": [], "ok": True, "date": "2026-11-03"},
    )
    (results / "notes.txt").write_text("raw log", encoding="utf-8")
    text = build_metrics(results, tmp_path / "METRICS.md")
    other = text.split("## Other result files")[1]
    assert "| `results/phase0_baseline.json` | score: 1.25; p95_ms: 4200 | 2026-11-03 |" in other
    assert "| `results/notes.txt` | no top-level number | - |" in other
    assert all(row[2] == NOT_MEASURED for row in table_rows(text))


def test_invalid_json_is_an_error(tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "sql_accuracy.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ResultFileError, match=r"sql_accuracy\.json"):
        load_results(results)


def test_top_level_list_is_an_error(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write(results, "load_test.json", [1, 2])
    with pytest.raises(ResultFileError, match="JSON object"):
        load_results(results)


def test_wrong_value_type_is_an_error_not_a_number() -> None:
    results = {"sql_accuracy.json": {"execution_accuracy": "high", "n_questions": 40}}
    with pytest.raises(ResultFileError, match="execution_accuracy"):
        build_row(spec("Execution accuracy"), results)


def test_main_returns_1_on_bad_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results"
    write(results, "calibration.json", {"cohen_kappa": {"accuracy": "n/a"}})
    output = tmp_path / "METRICS.md"
    assert main(["--results-dir", str(results), "--output", str(output)]) == 1
    assert "calibration.json" in capsys.readouterr().err
    assert not output.exists()


def test_main_writes_output(tmp_path: Path) -> None:
    output = tmp_path / "METRICS.md"
    assert main(["--results-dir", str(tmp_path / "none"), "--output", str(output)]) == 0
    assert output.read_text(encoding="utf-8").startswith("# Metrics")


def test_formatters() -> None:
    assert fmt_number(3) == "3"
    assert fmt_number(0.123) == "0.12"
    assert fmt_percent(0.5) == "50.0%"
    assert fmt_kappa(0.61) == "0.61"
    assert fmt_kappa({"grounding": 0.7, "accuracy": 0.5}) == "accuracy 0.50, grounding 0.70"
    assert fmt_score_by_type({"faq": {"mean": 2, "std": 0.25}}) == "faq 2 ± 0.25"
    assert (
        fmt_models([{"model": "mistral-small", "score": 1.5, "cost_per_request_usd": 0.0012}])
        == "mistral-small 1.50 ($0.0012)"
    )
    with pytest.raises(TypeError):
        fmt_number(True)
    with pytest.raises(TypeError):
        fmt_models([])


def test_get_path() -> None:
    assert get_path({"a": {"b": 2}}, "a.b") == 2
    assert get_path({"a": {"b": 2}}, "a.c") is None
    assert get_path({"a": 1}, "a.b") is None
