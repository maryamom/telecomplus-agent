import json
from typing import Any

import pytest
from starlette.testclient import TestClient

from common.contracts import ActionRequest
from mcp_server import actions, auth
from mcp_server.__main__ import build_http_app

TOKENS = {"tok-alice": 7, "tok-bob": 9}
BASE_URL = "http://127.0.0.1:8001"  # the SDK only accepts local Host headers by default
HEADERS = {
    "accept": "application/json, text/event-stream",
    "content-type": "application/json",
}


def test_parse_tokens_accepts_a_valid_table() -> None:
    assert auth.parse_tokens('{"a": 1, "b": 2}') == {"a": 1, "b": 2}


@pytest.mark.parametrize(
    "raw",
    ["not json", "[1]", '{"": 1}', '{"a": 0}', '{"a": "7"}', '{"a": true}', '{"a": 1.5}'],
)
def test_parse_tokens_rejects_bad_tables(raw: str) -> None:
    with pytest.raises(ValueError):
        auth.parse_tokens(raw)


@pytest.mark.parametrize(
    "header", [None, "", "Bearer", "Bearer ", "Basic tok-alice", "Bearer wrong", "tok-alice"]
)
def test_session_for_token_refuses_missing_or_wrong_token(header: str | None) -> None:
    assert auth.session_for_token(header, TOKENS) is None


def test_session_for_token_maps_token_to_customer() -> None:
    session = auth.session_for_token("Bearer tok-bob", TOKENS)
    assert session is not None and session.customer_id == 9


def test_build_http_app_refuses_an_empty_token_table() -> None:
    with pytest.raises(ValueError):
        build_http_app({})


def test_stdio_session_needs_a_configured_customer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "get_auth_settings", lambda: auth.AuthSettings(_env_file=None))
    with pytest.raises(PermissionError):
        auth.current_session()
    monkeypatch.setattr(
        auth,
        "get_auth_settings",
        lambda: auth.AuthSettings(_env_file=None, mcp_stdio_customer_id=5),
    )
    assert auth.current_session().customer_id == 5


def rpc(method: str, params: dict[str, Any], id_: int = 1) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": id_, "method": method, "params": params})


def call_tool(client: TestClient, token: str | None, name: str, arguments: dict[str, Any]) -> Any:
    headers = dict(HEADERS)
    if token is not None:
        headers["authorization"] = f"Bearer {token}"
    body = rpc("tools/call", {"name": name, "arguments": arguments})
    return client.post("/mcp", content=body, headers=headers)


@pytest.fixture
def inserted(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    customers: list[int] = []

    def fake(db_url: str, customer_id: int, tool: str, args: dict[str, Any]) -> ActionRequest:
        customers.append(customer_id)
        return ActionRequest(id="req-1", tool=tool, args=args)

    monkeypatch.setattr(actions, "insert_pending", fake)
    return customers


def test_http_refuses_missing_and_wrong_token(inserted: list[int]) -> None:
    args = {"category": "billing", "description": "x"}
    with TestClient(build_http_app(TOKENS), base_url=BASE_URL) as client:
        for token in (None, "wrong", ""):
            response = call_tool(client, token, "create_ticket", args)
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
    assert inserted == []


def test_http_customer_comes_from_the_token_not_the_arguments(inserted: list[int]) -> None:
    args = {"category": "billing", "description": "x", "customer_id": 9}
    with TestClient(build_http_app(TOKENS), base_url=BASE_URL) as client:
        first = call_tool(client, "tok-alice", "create_ticket", args)
        second = call_tool(client, "tok-bob", "create_ticket", args)
    assert first.status_code == second.status_code == 200
    assert inserted == [7, 9]


def test_no_tool_accepts_a_customer_id() -> None:
    with TestClient(build_http_app(TOKENS), base_url=BASE_URL) as client:
        response = client.post(
            "/mcp",
            content=rpc("tools/list", {}),
            headers={**HEADERS, "authorization": "Bearer tok-alice"},
        )
    assert response.status_code == 200
    payload = next(
        line.removeprefix("data:").strip()
        for line in response.text.splitlines()
        if line.startswith(("data:", "{"))
    )
    tools = json.loads(payload)["result"]["tools"]
    assert len(tools) == 5
    for tool in tools:
        assert not any("customer" in name for name in tool["inputSchema"]["properties"])
