import httpx
import pytest

from common.settings import Settings
from ui.client import UIError
from ui.feedback import feedback_payload, send_feedback


def _settings(public: str = "pk", secret: str = "sk") -> Settings:
    return Settings(langfuse_public_key=public, langfuse_secret_key=secret)


def _raise_connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("down")


def test_payload_up_uses_session_without_trace() -> None:
    p = feedback_payload("up", "t1", 2)
    assert p["value"] == 1 and p["sessionId"] == "t1" and "traceId" not in p


def test_payload_down_uses_trace_when_given() -> None:
    p = feedback_payload("down", "t1", 0, trace_id="tr")
    assert p["value"] == 0 and p["traceId"] == "tr" and "sessionId" not in p


def test_payload_rejects_bad_input() -> None:
    with pytest.raises(UIError):
        feedback_payload("meh", "t1", 0)  # type: ignore[arg-type]
    with pytest.raises(UIError):
        feedback_payload("up", "", 0)


def test_send_posts_with_basic_auth() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "s"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    send_feedback(feedback_payload("up", "t1", 0), _settings(), client)
    assert seen[0].url.path == "/api/public/scores"
    assert seen[0].headers["authorization"].startswith("Basic ")


def test_send_failures() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    payload = feedback_payload("up", "t1", 0)
    with pytest.raises(UIError, match="401"):
        send_feedback(payload, _settings(), client)
    with pytest.raises(UIError, match="not configured"):
        send_feedback(payload, _settings(public=""), client)
    boom = httpx.Client(transport=httpx.MockTransport(_raise_connect_error))
    with pytest.raises(UIError, match="unreachable"):
        send_feedback(payload, _settings(), boom)
