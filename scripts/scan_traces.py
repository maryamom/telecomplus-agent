"""Scan recent Langfuse traces for personal data and write `results/pii_scan.json`.

Usage: `make scan-traces FROM=2026-12-06T00:00:00Z` or
`uv run python -m scripts.scan_traces --from <ISO timestamp> [--to ...]`.

Reads every trace and every observation (generations, spans) of the window through the Langfuse
public API (keys from settings) and searches their serialised payloads for e-mail addresses,
French phone numbers and IBANs. The patterns are this script's own, independent of
`agent/guardrails/pii.py`, so the masker does not grade itself. Masked tags such as `[EMAIL]` do
not match. The report holds counts and object ids only, never a matched value.
"""

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from common.settings import Settings

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results" / "pii_scan.json"
PAGE_SIZE = 100

PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
    # French numbers: 0X XX XX XX XX or +33 X XX XX XX XX, with or without separators; the
    # look-arounds keep long numbers (timestamps, ids) from matching a slice of their digits.
    "phone": re.compile(r"(?<![\d+])(?:\+33[\s.-]?|0)[1-9](?:[\s.-]?\d{2}){4}(?!\d)"),
    "iban": re.compile(
        r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}"
        r"(?:[ ]?[A-Z0-9]{1,3})?(?![A-Za-z0-9])"
    ),
}


def find_pii(text: str) -> Counter[str]:
    """Number of matches of each kind of personal data in `text`."""
    return Counter({kind: len(p.findall(text)) for kind, p in PATTERNS.items() if p.search(text)})


def scan(objects: Iterable[Mapping[str, Any]]) -> tuple[int, Counter[str], list[str]]:
    """(objects scanned, matches by kind, ids of the objects holding any)."""
    scanned = 0
    totals: Counter[str] = Counter()
    flagged: list[str] = []
    for obj in objects:
        scanned += 1
        found = find_pii(json.dumps(obj, ensure_ascii=False, default=str))
        if found:
            totals.update(found)
            flagged.append(str(obj.get("id", "?")))
    return scanned, totals, flagged


def fetch_pages(
    settings: Settings,
    path: str,
    params: Mapping[str, Any],
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Every object of a paginated Langfuse public endpoint."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise RuntimeError("Langfuse keys are not configured")
    http = client or httpx.Client(timeout=30)
    auth = (settings.langfuse_public_key, settings.langfuse_secret_key)
    url = settings.langfuse_host.rstrip("/") + path
    out: list[dict[str, Any]] = []
    page = 1
    while True:
        response = http.get(url, params={**params, "page": page, "limit": PAGE_SIZE}, auth=auth)
        response.raise_for_status()
        body = response.json()
        out.extend(body.get("data", []))
        if page >= body.get("meta", {}).get("totalPages", 1):
            return out
        page += 1


def build_report(
    traces: Sequence[Mapping[str, Any]],
    observations: Sequence[Mapping[str, Any]],
    window: Mapping[str, str | None],
) -> dict[str, Any]:
    n_traces, trace_hits, trace_ids = scan(traces)
    n_obs, obs_hits, obs_ids = scan(observations)
    hits = trace_hits + obs_hits
    return {
        "date": datetime.now(UTC).date().isoformat(),
        "window": dict(window),
        "traces_scanned": n_traces,
        "observations_scanned": n_obs,
        "matches": {kind: hits.get(kind, 0) for kind in PATTERNS},
        "objects_with_pii": len(trace_ids) + len(obs_ids),
        "trace_ids": trace_ids,
        "observation_ids": obs_ids,
        "patterns": "e-mail, French phone number, IBAN (scripts/scan_traces.py)",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write results/pii_scan.json from Langfuse")
    parser.add_argument("--from", dest="start", required=True, help="ISO timestamp")
    parser.add_argument("--to", dest="end", help="ISO timestamp")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    settings = Settings()
    trace_params: dict[str, Any] = {"fromTimestamp": args.start}
    obs_params: dict[str, Any] = {"fromStartTime": args.start}
    if args.end:
        trace_params["toTimestamp"] = args.end
        obs_params["toStartTime"] = args.end
    try:
        traces = fetch_pages(settings, "/api/public/traces", trace_params)
        observations = fetch_pages(settings, "/api/public/observations", obs_params)
    except (RuntimeError, httpx.HTTPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not traces and not observations:
        print("error: no trace in this window; nothing was scanned", file=sys.stderr)
        return 1
    report = build_report(traces, observations, {"from": args.start, "to": args.end})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"scanned {report['traces_scanned']} traces"
        f" + {report['observations_scanned']} observations: "
        f"{report['objects_with_pii']} with personal data -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
