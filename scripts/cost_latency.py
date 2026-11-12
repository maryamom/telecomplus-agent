"""Build `results/cost_latency.json` from the Langfuse traces of a full test-set run.

Usage: `uv run python -m scripts.cost_latency --from 2026-11-12T08:00:00Z [--to ...]
[--tag run:full-1] [--output results/cost_latency.json]`

Reads `GET /api/public/traces` (basic auth with the Langfuse keys from settings). Each trace carries
`latency` (seconds) and `totalCost` (USD); the question type comes from the `qtype:<type>` tag
set by `common/tracing.py`. Traces with no cost or latency are counted in `n_skipped`,
not averaged in.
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

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results" / "cost_latency.json"
PAGE_SIZE = 100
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


def fetch_traces(
    settings: Settings,
    from_timestamp: str,
    to_timestamp: str | None = None,
    tag: str | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """All traces in the window, following pagination."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise RuntimeError("Langfuse keys are not configured")
    http = client or httpx.Client(timeout=30)
    auth = (settings.langfuse_public_key, settings.langfuse_secret_key)
    url = settings.langfuse_host.rstrip("/") + "/api/public/traces"
    traces: list[dict[str, Any]] = []
    page = 1
    while True:
        params: dict[str, Any] = {"page": page, "limit": PAGE_SIZE, "fromTimestamp": from_timestamp}
        if to_timestamp:
            params["toTimestamp"] = to_timestamp
        if tag:
            params["tags"] = tag
        response = http.get(url, params=params, auth=auth)
        response.raise_for_status()
        body = response.json()
        traces.extend(body.get("data", []))
        total_pages = body.get("meta", {}).get("totalPages", 1)
        if page >= total_pages:
            return traces
        page += 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write results/cost_latency.json from Langfuse")
    parser.add_argument("--from", dest="start", required=True, help="ISO timestamp, start of run")
    parser.add_argument("--to", dest="end", help="ISO timestamp, end of run")
    parser.add_argument("--tag", help="only traces with this Langfuse tag")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        traces = fetch_traces(Settings(), args.start, args.end, args.tag)
        report = build_report(traces)
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = {
        "date": datetime.now(UTC).date().isoformat(),
        "window": {"from": args.start, "to": args.end, "tag": args.tag},
        **report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
