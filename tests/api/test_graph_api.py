from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from agent.agents.action import ActionIntent
from agent.graph import SupervisorDecision, build_graph
from api import main
from common.contracts import Session
from tests.agent.test_agents import FakeClient
from tests.conftest import FakeLLM

INTENT = ActionIntent(tool="create_ticket", category="billing", description="wrong bill")


def route(name: str) -> SupervisorDecision:
    return SupervisorDecision(route=name)  # type: ignore[arg-type]


@pytest.fixture
def mcp() -> FakeClient:
    return FakeClient()


@pytest.fixture
def client(mcp: FakeClient) -> Iterator[TestClient]:
    saver = MemorySaver()

    def factory(session: Session) -> Any:
        return build_graph(mcp, checkpointer=saver)

    main.app.dependency_overrides[main.get_graph_factory] = lambda: factory
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def chat(client: TestClient, thread: str = "t1", customer: int = 7) -> Any:
    body = {"customer_id": customer, "message": "open a ticket", "thread_id": thread}
    return client.post("/chat", json={**body, "agent": "graph"})


def confirm(client: TestClient, decision: str, thread: str = "t1", customer: int = 7) -> Any:
    body = {"customer_id": customer, "thread_id": thread, "decision": decision}
    return client.post("/confirm", json=body)


def executions(mcp: FakeClient) -> list[str]:
    return [c[0] for c in mcp.calls if c[0] == "execute_action"]


def test_chat_returns_the_pending_action(
    client: TestClient, mcp: FakeClient, fake_llm: FakeLLM
) -> None:
    fake_llm.script(route("action"), INTENT)
    response = chat(client)
    assert response.status_code == 200
    pending = response.json()["answer"]["pending_action"]
    assert pending["tool"] == "create_ticket" and pending["status"] == "pending"
    assert executions(mcp) == []


def test_confirm_runs_the_action_once(
    client: TestClient, mcp: FakeClient, fake_llm: FakeLLM
) -> None:
    fake_llm.script(route("action"), INTENT)
    chat(client)
    fake_llm.script(route("synthesize"), "Ticket opened.")
    response = confirm(client, "confirm")
    assert response.status_code == 200
    assert response.json()["answer"] == {
        "text": "Ticket opened.",
        "sources": [],
        "pending_action": None,
    }
    assert executions(mcp) == ["execute_action"]
    assert confirm(client, "confirm").status_code == 409
    assert executions(mcp) == ["execute_action"]


def test_reject_does_not_execute(client: TestClient, mcp: FakeClient, fake_llm: FakeLLM) -> None:
    fake_llm.script(route("action"), INTENT)
    chat(client)
    fake_llm.script(route("synthesize"), "Cancelled.")
    assert confirm(client, "reject").status_code == 200
    assert executions(mcp) == []


def test_confirm_without_pending_action_is_409(client: TestClient) -> None:
    assert confirm(client, "confirm", thread="unknown").status_code == 409


def test_other_customer_cannot_confirm(
    client: TestClient, mcp: FakeClient, fake_llm: FakeLLM
) -> None:
    fake_llm.script(route("action"), INTENT)
    chat(client)
    assert confirm(client, "confirm", customer=8).status_code == 404
    assert chat(client, customer=8).status_code == 404
    assert executions(mcp) == []


def test_chat_on_paused_thread_is_409(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.script(route("action"), INTENT)
    chat(client)
    assert chat(client).status_code == 409


def test_confirm_rejects_unknown_decision(client: TestClient) -> None:
    assert confirm(client, "maybe").status_code == 422
