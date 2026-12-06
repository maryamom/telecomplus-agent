"""Scan recent Langfuse traces for personal data and write `results/pii_scan.json`.

Usage: `make scan-traces FROM=2026-12-06T00:00:00Z` or
`uv run python -m scripts.scan_traces --from <ISO timestamp> [--to ...]`.

Reads every observation (generations, spans) of the window through the Langfuse public API v2
(`/api/public/v2/observations`, keys from settings; the v1 traces endpoint is gone) and
searches their serialised payloads for e-mail addresses,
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
from scripts.langfuse_api import fetch_observations, group_by_trace

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "results" / "pii_scan.json"
# Inputs, outputs and metadata of every observation; trace input/output live on the root one.
FIELDS = ("core", "basic", "io", "metadata")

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


def build_report(
    observations: Sequence[Mapping[str, Any]],
    window: Mapping[str, str | None],
) -> dict[str, Any]:
    """Counts and ids only. A trace is flagged when any of its observations holds personal data."""
    n_obs, hits, obs_ids = scan(observations)
    flagged = set(obs_ids)
    trace_ids = sorted(
        {str(o.get("traceId") or "?") for o in observations if str(o.get("id", "?")) in flagged}
    )
    return {
        "date": datetime.now(UTC).date().isoformat(),
        "window": dict(window),
        "traces_scanned": len(group_by_trace(observations)),
        "observations_scanned": n_obs,
        "matches": {kind: hits.get(kind, 0) for kind in PATTERNS},
        "objects_with_pii": len(obs_ids),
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
    try:
        observations = fetch_observations(Settings(), args.start, args.end, FIELDS)
    except (RuntimeError, httpx.HTTPError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not observations:
        print("error: no trace in this window; nothing was scanned", file=sys.stderr)
        return 1
    report = build_report(observations, {"from": args.start, "to": args.end})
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
