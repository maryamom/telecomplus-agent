"""UI logic without Streamlit: demo login, API calls, payload builders. Easy to unit test.

The demo token maps to a customer id on the UI side only because the API has no authentication
yet (see `api/main.py`). The id never comes from text typed in the chat.
"""

import json
import os
from collections.abc import Mapping
from typing import Any

import httpx

from common.contracts import AgentAnswer

DEFAULT_API_URL = "http://localhost:8000"
DISCLAIMER = (
    "Demo with FICTIONAL data. You are talking to an AI assistant, not a human agent. "
    "Answers can be wrong."
)
TIMEOUT_S = 60.0


class UIError(Exception):
    """An error whose message is safe to show to the person using the demo."""


def load_demo_customers(raw: str | None = None) -> dict[str, int]:
    """Parse `DEMO_CUSTOMERS` (JSON object token -> customer id). Invalid input raises `UIError`."""
    text = os.environ.get("DEMO_CUSTOMERS", "") if raw is None else raw
    if not text.strip():
        raise UIError("DEMO_CUSTOMERS is not set (JSON object: demo token -> customer id)")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UIError("DEMO_CUSTOMERS is not valid JSON") from exc
    if not isinstance(data, dict) or not data:
        raise UIError("DEMO_CUSTOMERS must be a non-empty JSON object")
    customers: dict[str, int] = {}
    for token, cid in data.items():
        if not isinstance(cid, int) or isinstance(cid, bool) or cid <= 0:
            raise UIError("every customer id in DEMO_CUSTOMERS must be a positive integer")
        customers[str(token)] = cid
    return customers


def login(token: str, customers: Mapping[str, int]) -> int:
    """Customer id for a demo token, or `UIError` when the token is unknown."""
    try:
        return customers[token.strip()]
    except KeyError:
        raise UIError("unknown demo token") from None


def chat_payload(customer_id: int, message: str, thread_id: str) -> dict[str, Any]:
    """Body of POST /chat. The demo runs the supervisor graph (actions need a confirmation)."""
    if not message.strip():
        raise UIError("the message is empty")
    return {
        "customer_id": customer_id,
        "message": message,
        "thread_id": thread_id,
        "agent": "graph",
    }


def confirm_payload(customer_id: int, thread_id: str, approve: bool) -> dict[str, Any]:
    """Body of POST /confirm, in the API's schema (`decision` is `confirm` or `reject`)."""
    return {
        "customer_id": customer_id,
        "thread_id": thread_id,
        "decision": "confirm" if approve else "reject",
    }


def auth_headers(token: str | None) -> dict[str, str]:
    """`Authorization` header for a deployed API (API_REQUIRE_TOKEN on); empty without a token."""
    return {"Authorization": f"Bearer {token}"} if token else {}


def format_sources(sources: list[str]) -> str:
    """Markdown list of sources, empty string when there are none."""
    return "\n".join(f"- {s}" for s in sources)


class ApiClient:
    """Thin HTTP client for the FastAPI service."""

    def __init__(self, base_url: str = DEFAULT_API_URL, client: httpx.Client | None = None) -> None:
        self._http = client or httpx.Client(base_url=base_url, timeout=TIMEOUT_S)

    def _post(self, path: str, payload: dict[str, Any], token: str | None = None) -> dict[str, Any]:
        try:
            response = self._http.post(path, json=payload, headers=auth_headers(token))
        except httpx.HTTPError as exc:
            raise UIError("the API is unreachable") from exc
        if response.status_code >= 400:
            raise UIError(f"the API answered with an error ({response.status_code})")
        body = response.json()
        if not isinstance(body, dict):
            raise UIError("unexpected API response")
        return body

    def chat(
        self, customer_id: int, message: str, thread_id: str, token: str | None = None
    ) -> AgentAnswer:
        body = self._post("/chat", chat_payload(customer_id, message, thread_id), token)
        return AgentAnswer.model_validate(body["answer"])

    def confirm(
        self, customer_id: int, thread_id: str, approve: bool, token: str | None = None
    ) -> AgentAnswer:
        body = self._post("/confirm", confirm_payload(customer_id, thread_id, approve), token)
        return AgentAnswer.model_validate(body["answer"])
