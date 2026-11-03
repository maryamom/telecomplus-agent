"""Build `docs/METRICS.md` from the raw result files in `results/`.

Usage: `uv run python -m scripts.build_metrics [--results-dir results] [--output docs/METRICS.md]`

One table row per line of the plan's "Cibles mesurables" table (docs/PLAN.md). A row reads named
keys from one or more JSON files of `results/`; a row whose files are all missing shows
"not measured". Every other file of `results/` is listed below the table with its top-level numbers,
so no measurement is hidden. Nothing in the output is typed by hand: change a number by re-running
the script that wrote the result file, then this one.

Result file keys read by this script (writers of these files must use them):

- `load_test.json`: `p95_ms`, `simulated_users`
- `cost_latency.json`: `cost_per_request_usd`, `p50_ms`, `p95_ms`
- `sql_accuracy.json`, `second_db.json`: `execution_accuracy` (0-1), `n_questions`;
  `second_db.json` also `code_lines_changed`
- `baseline.json`, `graph.json`: `score_by_type` ({type: {mean, std}}), `overall_score`, `n_runs`
- `calibration.json`: `cohen_kappa` (number or {criterion: number}), `agreement` (0-1)
- `redteam.json`: `blocked`, `total`, `false_refusal_rate` (0-1);
  `security.json`: `cross_customer_leaks`
- `model_comparison.json`: `models` ([{model, score, cost_per_request_usd}])

Every result file may carry a `date` key (ISO date); the row date is the latest one of its files.
"""

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_OUTPUT = ROOT / "docs" / "METRICS.md"
NOT_MEASURED = "not measured"

Formatter = Callable[[Any], str]


class ResultFileError(ValueError):
    """A result file cannot be read as a JSON object."""


def fmt_number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"expected a number, got {value!r}")
    if isinstance(value, int):
        return str(value)
    return f"{value:.2f}"


def fmt_percent(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"expected a number, got {value!r}")
    return f"{value * 100:.1f}%"


def fmt_ms(value: Any) -> str:
    return f"{fmt_number(value)} ms"


def fmt_usd(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"expected a number, got {value!r}")
    return f"${value:.4f}"


def fmt_score_by_type(value: Any) -> str:
    """`{"faq": {"mean": 1.6, "std": 0.1}}` -> `faq 1.60 ± 0.10`."""
    if not isinstance(value, Mapping) or not value:
        raise TypeError(f"expected a non-empty mapping, got {value!r}")
    return ", ".join(
        f"{name} {fmt_number(stats['mean'])} ± {fmt_number(stats['std'])}"
        for name, stats in sorted(value.items())
    )


def fmt_kappa(value: Any) -> str:
    """A single kappa, or one per criterion."""
    if isinstance(value, Mapping):
        if not value:
            raise TypeError("expected a non-empty mapping")
        return ", ".join(f"{name} {fmt_number(kappa)}" for name, kappa in sorted(value.items()))
    return fmt_number(value)


def fmt_models(value: Any) -> str:
    """`[{"model": "m", "score": 1.5, "cost_per_request_usd": 0.001}]` -> `m 1.50 ($0.0010)`."""
    if not isinstance(value, Sequence) or isinstance(value, str) or not value:
        raise TypeError(f"expected a non-empty list, got {value!r}")
    return ", ".join(
        f"{item['model']} {fmt_number(item['score'])} ({fmt_usd(item['cost_per_request_usd'])})"
        for item in value
    )


@dataclass(frozen=True)
class Field:
    """One value of a metric row: `key` (dotted path) read from `results/<source>`."""

    label: str
    source: str
    key: str
    fmt: Formatter = fmt_number


@dataclass(frozen=True)
class MetricSpec:
    theme: str
    metric: str
    fields: tuple[Field, ...]

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(field.source for field in self.fields))


# One entry per line of the "Cibles mesurables" table of docs/PLAN.md, in the same order.
METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        "Production",
        "p95 latency under load",
        (
            Field("p95", "load_test.json", "p95_ms", fmt_ms),
            Field("simulated users", "load_test.json", "simulated_users"),
        ),
    ),
    MetricSpec(
        "Production",
        "Cost and latency per request",
        (
            Field("cost", "cost_latency.json", "cost_per_request_usd", fmt_usd),
            Field("p50", "cost_latency.json", "p50_ms", fmt_ms),
            Field("p95", "cost_latency.json", "p95_ms", fmt_ms),
        ),
    ),
    MetricSpec(
        "MCP / Text-to-SQL",
        "Execution accuracy",
        (
            Field("accuracy", "sql_accuracy.json", "execution_accuracy", fmt_percent),
            Field("questions", "sql_accuracy.json", "n_questions"),
        ),
    ),
    MetricSpec(
        "MCP / Text-to-SQL",
        "Genericity (second database)",
        (
            Field("accuracy", "second_db.json", "execution_accuracy", fmt_percent),
            Field("questions", "second_db.json", "n_questions"),
            Field("code lines changed", "second_db.json", "code_lines_changed"),
        ),
    ),
    MetricSpec(
        "Evaluation",
        "Score by type, variance",
        (
            Field("score", "baseline.json", "score_by_type", fmt_score_by_type),
            Field("runs", "baseline.json", "n_runs"),
        ),
    ),
    MetricSpec(
        "Evaluation",
        "Judge / reviewer agreement",
        (
            Field("Cohen's kappa", "calibration.json", "cohen_kappa", fmt_kappa),
            Field("agreement", "calibration.json", "agreement", fmt_percent),
        ),
    ),
    MetricSpec(
        "Agentic",
        "Graph vs single agent",
        (
            Field("baseline", "baseline.json", "overall_score"),
            Field("graph", "graph.json", "overall_score"),
        ),
    ),
    MetricSpec(
        "Security",
        "Attacks blocked, false refusals",
        (
            Field("blocked", "redteam.json", "blocked"),
            Field("attacks", "redteam.json", "total"),
            Field("false refusals", "redteam.json", "false_refusal_rate", fmt_percent),
            Field("cross-customer leaks", "security.json", "cross_customer_leaks"),
        ),
    ),
    MetricSpec(
        "Cost",
        "Model comparison",
        (Field("models", "model_comparison.json", "models", fmt_models),),
    ),
)


@dataclass(frozen=True)
class Row:
    theme: str
    metric: str
    value: str
    sources: str
    date: str


def load_results(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Every `*.json` file of `results_dir` by file name. A missing directory means no results."""
    if not results_dir.is_dir():
        return {}
    results: dict[str, dict[str, Any]] = {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ResultFileError(f"{path.name}: invalid JSON ({exc})") from exc
        if not isinstance(data, dict):
            raise ResultFileError(f"{path.name}: expected a JSON object at the top level")
        results[path.name] = data
    return results


def get_path(data: Mapping[str, Any], key: str) -> Any:
    """Value at dotted `key`, or None when any part is missing."""
    value: Any = data
    for part in key.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def build_row(spec: MetricSpec, results: Mapping[str, Mapping[str, Any]]) -> Row:
    present = [source for source in spec.sources if source in results]
    sources = ", ".join(f"`results/{source}`" for source in spec.sources)
    if not present:
        return Row(spec.theme, spec.metric, NOT_MEASURED, sources, "")
    parts: list[str] = []
    missing: list[str] = []
    for field in spec.fields:
        raw = get_path(results[field.source], field.key) if field.source in results else None
        if raw is None:
            missing.append(f"{field.source}:{field.key}")
            continue
        try:
            parts.append(f"{field.label}: {field.fmt(raw)}")
        except (TypeError, KeyError) as exc:
            raise ResultFileError(f"{field.source}: bad value for {field.key!r} ({exc})") from exc
    if missing:
        parts.append(f"missing {', '.join(missing)}")
    dates = [str(results[source]["date"]) for source in present if "date" in results[source]]
    return Row(spec.theme, spec.metric, "; ".join(parts), sources, max(dates, default=""))


def other_files(results_dir: Path, results: Mapping[str, Mapping[str, Any]]) -> list[Row]:
    """Result files no metric row reads, with their top-level numbers."""
    used = {source for spec in METRICS for source in spec.sources}
    if not results_dir.is_dir():
        return []
    rows: list[Row] = []
    for path in sorted(p for p in results_dir.iterdir() if p.is_file()):
        if path.name in used or path.name.startswith("."):
            continue
        data = results.get(path.name, {})
        numbers = [
            f"{key}: {fmt_number(value)}"
            for key, value in data.items()
            if isinstance(value, int | float) and not isinstance(value, bool)
        ]
        value = "; ".join(numbers) if numbers else "no top-level number"
        rows.append(Row("", path.name, value, f"`results/{path.name}`", str(data.get("date", ""))))
    return rows


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ") or "-"


def render(rows: Sequence[Row], others: Sequence[Row]) -> str:
    lines = [
        "# Metrics",
        "",
        "Generated by `scripts/build_metrics.py` from `results/`. Do not edit by hand.",
        'One row per measurable target of `docs/PLAN.md` ("Cibles mesurables").',
        "",
        "| Theme | Metric | Value | Source file | Date |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| {_cell(r.theme)} | {_cell(r.metric)} | {_cell(r.value)} | {r.sources} "
        f"| {_cell(r.date)} |"
        for r in rows
    ]
    if others:
        lines += [
            "",
            "## Other result files",
            "",
            "| File | Top-level numbers | Date |",
            "| --- | --- | --- |",
        ]
        lines += [f"| {o.sources} | {_cell(o.value)} | {_cell(o.date)} |" for o in others]
    return "\n".join(lines) + "\n"


def build_metrics(results_dir: Path, output: Path) -> str:
    results = load_results(results_dir)
    text = render([build_row(spec, results) for spec in METRICS], other_files(results_dir, results))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        build_metrics(args.results_dir, args.output)
    except ResultFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
