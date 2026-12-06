"""Read observations from the Langfuse public API (v2), shared by the measurement scripts.

Langfuse Cloud removed `GET /api/public/traces` and `GET /api/public/observations` (v1) on
2026-11-16; they now answer 410 Gone. The replacement is `GET /api/public/v2/observations`:
cursor pagination (`meta.cursor`, absent on the last page), a `fromStartTime`/`toStartTime`
window on each observation's start time, and field groups chosen with `fields`. Traces have no
endpoint of their own any more: callers group the observations by `traceId`.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx

from common.settings import Settings

OBSERVATIONS_PATH = "/api/public/v2/observations"
PAGE_SIZE = 1000  # the maximum the v2 endpoint accepts
MAX_PAGES = 10_000  # a guard against a server that never stops returning a cursor


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(value: Any) -> datetime | None:
    """A Langfuse ISO timestamp as an aware datetime, or None when missing or malformed."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def fetch_observations(
    settings: Settings,
    from_start: str,
    to_start: str | None,
    fields: Sequence[str],
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Every observation that started in [from_start, to_start), following the cursor.

    `to_start` defaults to now: the API asks for both bounds to be set.
    """
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise RuntimeError("Langfuse keys are not configured")
    http = client or httpx.Client(timeout=60)
    auth = (settings.langfuse_public_key, settings.langfuse_secret_key)
    url = settings.langfuse_host.rstrip("/") + OBSERVATIONS_PATH
    params: dict[str, Any] = {
        "fromStartTime": from_start,
        "toStartTime": to_start or now_iso(),
        "fields": ",".join(fields),
        "limit": PAGE_SIZE,
    }
    out: list[dict[str, Any]] = []
    for _ in range(MAX_PAGES):
        response = http.get(url, params=params, auth=auth)
        response.raise_for_status()
        body = response.json()
        out.extend(body.get("data") or [])
        cursor = (body.get("meta") or {}).get("cursor")
        if not cursor:  # an empty page can still carry a cursor: only its absence ends the list
            return out
        params["cursor"] = cursor
    raise RuntimeError(f"more than {MAX_PAGES} pages of observations; narrow the window")


def group_by_trace(observations: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for obs in observations:
        groups[str(obs.get("traceId") or "?")].append(obs)
    return dict(groups)
