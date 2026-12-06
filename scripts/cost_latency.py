"""Build `results/cost_latency.json` from the Langfuse traces of a full test-set run.

Usage: `uv run python -m scripts.cost_latency --from 2026-11-12T08:00:00Z [--to ...]
[--tag run:full-1] [--output results/cost_latency.json]`

Reads `GET /api/public/v2/observations` (basic auth with the Langfuse keys from settings; the v1
traces endpoint is gone) and rebuilds each trace from its observations: cost = sum of their
`totalCost` (USD), latency = first start to last end. The question type comes from the
`qtype:<type>` tag set by `common/tracing.py`. Traces with no cost or latency are counted in
`n_skipped`, not averaged in.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from common.settings import Settings
from scripts.langfuse_api import fetch_observations, group_by_trace, parse_time

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results" / "cost_latency.json"
FIELDS = ("core", "basic", "usage", "trace_context")
UNKNOWN_TYPE = "unknown"
QTYPE_PREFIX = "qtype:"


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty list")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def question_type(trace: Mapping[str, Any]) -> str:
    for tag in trace.get("tags") or []:
        if isinstance(tag, str) and tag.startswith(QTYPE_PREFIX):
            return tag[len(QTYPE_PREFIX) :] or UNKNOWN_TYPE
    return UNKNOWN_TYPE


def usable(trace: Mapping[str, Any]) -> bool:
    latency, cost = trace.get("latency"), trace.get("totalCost")
    return all(isinstance(v, int | float) and not isinstance(v, bool) for v in (latency, cost))


def summarize(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Cost per request and p50/p95 latency (ms) of usable traces. Raises on an empty list."""
    if not traces:
        raise ValueError("no usable traces")
    latencies_ms = [float(t["latency"]) * 1000 for t in traces]
    costs = [float(t["totalCost"]) for t in traces]
    return {
        "n_requests": len(traces),
        "cost_per_request_usd": sum(costs) / len(costs),
        "total_cost_usd": sum(costs),
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
    }


def build_report(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    good = [t for t in traces if usable(t)]
    report = summarize(good)
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for trace in good:
        groups[question_type(trace)].append(trace)
    report["n_skipped"] = len(traces) - len(good)
    report["by_question_type"] = {name: summarize(groups[name]) for name in sorted(groups)}
    return report


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def trace_from_observations(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One trace rebuilt from its observations.

    `totalCost` is the sum of the observations' costs (None when none has a cost), `latency` the
    seconds from the first start to the last end (None without a valid time), `tags` the trace
    tags carried by the observations (`trace_context` field group).
    """
    costs = [c for c in (_number(o.get("totalCost")) for o in observations) if c is not None]
    starts = [t for t in (parse_time(o.get("startTime")) for o in observations) if t]
    ends = [
        t for t in (parse_time(o.get("endTime") or o.get("startTime")) for o in observations) if t
    ]
    tags: list[str] = []
    for obs in observations:
        for tag in obs.get("tags") or []:
            if isinstance(tag, str) and tag not in tags:
                tags.append(tag)
    latency = (max(ends) - min(starts)).total_seconds() if starts and ends else None
    return {
        "id": str(observations[0].get("traceId") or "?") if observations else "?",
        "totalCost": sum(costs) if costs else None,
        "latency": latency if latency is not None and latency >= 0 else None,
        "tags": tags,
    }


def traces_from(
    observations: Sequence[Mapping[str, Any]], tag: str | None = None
) -> list[dict[str, Any]]:
    traces = [trace_from_observations(group) for group in group_by_trace(observations).values()]
    return [t for t in traces if tag is None or tag in t["tags"]]


def fetch_traces(
    settings: Settings,
    from_timestamp: str,
    to_timestamp: str | None = None,
    tag: str | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """The traces of the window, rebuilt from the v2 observations endpoint (see langfuse_api)."""
    observations = fetch_observations(settings, from_timestamp, to_timestamp, FIELDS, client)
    return traces_from(observations, tag)


def step_latencies(observations: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """p50/p95 duration (ms) of each kind of step, by observation name (`llm.router`, ...).

    Shows which step a latency budget goes to. Observations without valid times are left out.
    """
    durations: dict[str, list[float]] = defaultdict(list)
    for obs in observations:
        start, end = parse_time(obs.get("startTime")), parse_time(obs.get("endTime"))
        if start is None or end is None or end < start:
            continue
        durations[str(obs.get("name") or "unnamed")].append((end - start).total_seconds() * 1000)
    return {
        name: {
            "n": len(values),
            "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
        }
        for name, values in sorted(durations.items())
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write results/cost_latency.json from Langfuse")
    parser.add_argument("--from", dest="start", required=True, help="ISO timestamp, start of run")
    parser.add_argument("--to", dest="end", help="ISO timestamp, end of run")
    parser.add_argument("--tag", help="only traces with this Langfuse tag")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        observations = fetch_observations(Settings(), args.start, args.end, FIELDS)
        report = build_report(traces_from(observations, args.tag))
        report["by_step"] = step_latencies(observations)
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = {
        "date": datetime.now(UTC).date().isoformat(),
        "window": {"from": args.start, "to": args.end, "tag": args.tag},
        "unit": "one Langfuse trace; in this setup a trace is one model call, not one question",
        **report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
