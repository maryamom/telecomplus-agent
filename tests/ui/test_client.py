import json

import httpx
import pytest

from common.contracts import ActionRequest
from ui.client import (
    ApiClient,
    UIError,
    chat_payload,
    confirm_payload,
    format_sources,
    load_demo_customers,
    login,
)

ACTION = ActionRequest(id="a1", tool="change_plan", args={"plan": "X"})


def test_load_and_login() -> None:
    customers = load_demo_customers(json.dumps({"tok": 7}))
    assert login(" tok ", customers) == 7


@pytest.mark.parametrize("raw", ["", "{", "[]", "{}", '{"t": "7"}', '{"t": 0}', '{"t": true}'])
def test_load_rejects_bad_config(raw: str) -> None:
    with pytest.raises(UIError):
        load_demo_customers(raw)


def test_login_unknown_token() -> None:
    with pytest.raises(UIError):
        login("nope", {"tok": 7})


def test_payloads() -> None:
    # The demo talks to the graph, so actions come back for confirmation.
    assert chat_payload(7, "hi", "t") == {
        "customer_id": 7,
        "message": "hi",
        "thread_id": "t",
        "agent": "graph",
    }
    with pytest.raises(UIError):
        chat_payload(7, "  ", "t")


def test_confirm_payload_matches_the_api_schema() -> None:
    # api.main.ConfirmRequest forbids extra fields and expects `decision`.
    from api.main import ConfirmRequest

    for approve, decision in ((True, "confirm"), (False, "reject")):
        body = confirm_payload(7, "t", approve)
        assert body == {"customer_id": 7, "thread_id": "t", "decision": decision}
        ConfirmRequest.model_validate(body)


def test_requests_carry_the_bearer_token_when_given() -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"thread_id": "t", "answer": {"text": "ok"}})

    api = _api(httpx.MockTransport(handler))
    api.chat(7, "hi", "t", token="tok")
    api.chat(7, "hi", "t")
    assert seen == ["Bearer tok", None]


def test_format_sources() -> None:
    assert format_sources(["a", "b"]) == "- a\n- b"
    assert format_sources([]) == ""


def _api(transport: httpx.MockTransport) -> ApiClient:
    return ApiClient(client=httpx.Client(base_url="http://x", transport=transport))


def test_chat_parses_answer_with_pending_action() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["customer_id"] == 7
        answer = {"text": "ok", "sources": ["faq.pdf"], "pending_action": ACTION.model_dump()}
        return httpx.Response(200, json={"thread_id": "t", "answer": answer})

    answer = _api(httpx.MockTransport(handler)).chat(7, "hi", "t")
    assert answer.sources == ["faq.pdf"]
    assert answer.pending_action == ACTION


def test_api_error_and_unreachable() -> None:
    with pytest.raises(UIError, match="503"):
        _api(httpx.MockTransport(lambda r: httpx.Response(503))).chat(7, "hi", "t")

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(UIError, match="unreachable"):
        _api(httpx.MockTransport(boom)).confirm(7, "t", True)
