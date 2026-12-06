"""Bearer-token check on /chat and /confirm when API_REQUIRE_TOKEN is on."""

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from agent.graph import SupervisorDecision, build_graph
from api import main
from common.contracts import Session
from tests.agent.test_agents import FakeClient
from tests.conftest import FakeLLM

TOKENS = {"tok-seven": 7, "tok-eight": 8}


@pytest.fixture
def client() -> Iterator[TestClient]:
    saver = MemorySaver()
    mcp = FakeClient()

    def factory(session: Session) -> Any:
        return build_graph(mcp, checkpointer=saver)

    main.app.dependency_overrides[main.get_graph_factory] = lambda: factory
    main.app.dependency_overrides[main.get_token_table] = lambda: TOKENS
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def chat(client: TestClient, customer: int, token: str | None) -> Any:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    body = {"customer_id": customer, "message": "hello", "thread_id": "t1", "agent": "graph"}
    return client.post("/chat", json=body, headers=headers)


def test_chat_without_token_is_401(client: TestClient) -> None:
    response = chat(client, 7, None)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_chat_with_unknown_token_is_401(client: TestClient) -> None:
    assert chat(client, 7, "not-a-token").status_code == 401


def test_token_of_another_customer_is_403(client: TestClient) -> None:
    # A valid token cannot be used to act as a different customer.
    assert chat(client, 7, "tok-eight").status_code == 403


def test_confirm_checks_the_token_too(client: TestClient) -> None:
    body = {"customer_id": 7, "thread_id": "t1", "decision": "confirm"}
    assert client.post("/confirm", json=body).status_code == 401


def test_matching_token_reaches_the_graph(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.script(SupervisorDecision(route="refuse"))
    response = chat(client, 7, "tok-seven")
    assert response.status_code == 200


def test_check_caller_is_a_no_op_when_tokens_are_off() -> None:
    main.check_caller(7, None, None)  # no table: local mode, nothing raised


def test_check_caller_rejects_a_non_bearer_scheme() -> None:
    with pytest.raises(HTTPException) as exc:
        main.check_caller(7, "Basic tok-seven", TOKENS)
    assert exc.value.status_code == 401


def test_token_table_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_REQUIRE_TOKEN", raising=False)
    main.get_settings.cache_clear()
    try:
        assert main.get_token_table() is None
    finally:
        main.get_settings.cache_clear()
