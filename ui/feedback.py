"""Thumbs up / down feedback sent to Langfuse as a score. No Streamlit here, easy to test.

The API does not return a trace id yet, so a score is attached to the Langfuse session
(the chat `thread_id`) unless a trace id is given. The comment carries the answer index.
"""

from typing import Any, Literal

import httpx

from common.settings import Settings
from ui.client import UIError

SCORE_NAME = "user-feedback"
Rating = Literal["up", "down"]


def feedback_payload(
    rating: Rating,
    session_id: str,
    answer_index: int,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Body of `POST /api/public/scores`: 1 for thumbs up, 0 for thumbs down."""
    if rating not in ("up", "down"):
        raise UIError("rating must be 'up' or 'down'")
    if not trace_id and not session_id:
        raise UIError("a trace id or a session id is required")
    payload: dict[str, Any] = {
        "name": SCORE_NAME,
        "value": 1 if rating == "up" else 0,
        "dataType": "NUMERIC",
        "comment": f"thumbs {rating} on answer {answer_index}",
    }
    if trace_id:
        payload["traceId"] = trace_id
    else:
        payload["sessionId"] = session_id
    return payload


def send_feedback(
    payload: dict[str, Any], settings: Settings, client: httpx.Client | None = None
) -> None:
    """Send a score to Langfuse. Raises `UIError` with a safe message on any failure."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise UIError("Langfuse is not configured")
    http = client or httpx.Client(timeout=10.0)
    try:
        response = http.post(
            f"{settings.langfuse_host.rstrip('/')}/api/public/scores",
            json=payload,
            auth=(settings.langfuse_public_key, settings.langfuse_secret_key),
        )
    except httpx.HTTPError as exc:
        raise UIError("Langfuse is unreachable") from exc
    if response.status_code >= 400:
        raise UIError(f"Langfuse refused the feedback ({response.status_code})")
