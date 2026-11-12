import asyncio
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import SecretStr

from agent import graph as graph_module
from agent import mcp_client
from agent.agents.action import ActionIntent
from agent.approval import CONFIRM, REJECT, after_action, confirmation_text
from agent.graph import SupervisorDecision, build_graph
from agent.state import initial_state
from common.contracts import ActionRequest, Session
from mcp_server import auth
from tests.agent.test_agents import FakeClient
from tests.conftest import FakeLLM

SESSION = Session(customer_id=7)
CONFIG: Any = {"configurable": {"thread_id": "t1"}}
INTENT = ActionIntent(tool="create_ticket", category="billing", description="wrong bill")


def route(name: str) -> SupervisorDecision:
    return SupervisorDecision(route=name)  # type: ignore[arg-type]


def start(client: FakeClient, fake_llm: FakeLLM) -> Any:
    """Graph paused on a pending ticket."""
    fake_llm.script(route("action"), INTENT)
    graph = build_graph(client, checkpointer=MemorySaver())
    asyncio.run(graph.ainvoke(initial_state(SESSION, "open a ticket"), CONFIG))
    return graph


def executed(client: FakeClient) -> list[str]:
    return [c[0] for c in client.calls if c[0] == "execute_action"]


def test_unconfirmed_action_is_never_executed(fake_llm: FakeLLM) -> None:
    client = FakeClient()
    graph = start(client, fake_llm)
    assert graph.get_state(CONFIG).next == ("approval",)
    assert executed(client) == []


def test_confirm_executes_once_and_resumes(fake_llm: FakeLLM) -> None:
    client = FakeClient()
    graph = start(client, fake_llm)
    fake_llm.script(route("synthesize"), "Your ticket is open.")
    out = asyncio.run(graph.ainvoke(Command(resume=CONFIRM), CONFIG))
    assert client.calls[-1] == ("execute_action", "a1")
    assert executed(client) == ["execute_action"]
    assert out["pending_action"] is None
    assert out["results"]["action"]["executed"] is True
    assert out["answer"].text == "Your ticket is open."
    assert out["answer"].pending_action is None
    assert graph.get_state(CONFIG).next == ()


def test_reject_never_executes(fake_llm: FakeLLM) -> None:
    client = FakeClient()
    graph = start(client, fake_llm)
    fake_llm.script(route("synthesize"), "Nothing was done.")
    out = asyncio.run(graph.ainvoke(Command(resume=REJECT), CONFIG))
    assert executed(client) == []
    assert out["results"]["action"] == {"rejected": True}


@pytest.mark.parametrize("value", ["yes", "CONFIRM", True, ""])
def test_only_exact_confirm_executes(fake_llm: FakeLLM, value: Any) -> None:
    client = FakeClient()
    graph = start(client, fake_llm)
    fake_llm.script(route("synthesize"), "ok")
    asyncio.run(graph.ainvoke(Command(resume=value), CONFIG))
    assert executed(client) == []


def test_failed_execution_is_reported(fake_llm: FakeLLM) -> None:
    client = FakeClient()
    graph = start(client, fake_llm)
    client.fail = True
    fake_llm.script(route("synthesize"), "It failed.")
    out = asyncio.run(graph.ainvoke(Command(resume=CONFIRM), CONFIG))
    assert "error" in out["results"]["action"]
    assert out["pending_action"] is None


def test_thread_survives_a_rebuilt_graph(fake_llm: FakeLLM) -> None:
    """A new compiled graph on the same saver (as after a restart) resumes the paused thread."""
    saver = MemorySaver()
    fake_llm.script(route("action"), INTENT)
    first = build_graph(FakeClient(), checkpointer=saver)
    asyncio.run(first.ainvoke(initial_state(SESSION, "open a ticket"), CONFIG))
    client = FakeClient()
    second = build_graph(client, checkpointer=saver)
    fake_llm.script(route("synthesize"), "done")
    asyncio.run(second.ainvoke(Command(resume=CONFIRM), CONFIG))
    assert executed(client) == ["execute_action"]


def test_after_action_routes() -> None:
    pending = ActionRequest(id="a", tool="create_ticket")
    assert after_action({"pending_action": pending}) == "approval"
    assert after_action({"pending_action": None}) == "supervisor"
    assert after_action({}) == "supervisor"


def test_answer_turns_returns_the_pending_action_without_executing(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient()
    monkeypatch.setattr(graph_module, "token_for_customer", lambda customer_id: "tok")
    monkeypatch.setattr(graph_module.DataMCPClient, "for_token", lambda token: client)
    fake_llm.script(route("action"), INTENT)
    answer = graph_module.answer_turns(["hello", "open a ticket"], SESSION)
    assert answer.pending_action is not None and answer.pending_action.tool == "create_ticket"
    assert executed(client) == []


def test_token_for_customer(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = auth.AuthSettings(_env_file=None, mcp_tokens=SecretStr('{"tok-7": 7}'))  # type: ignore[call-arg]
    monkeypatch.setattr(mcp_client.auth, "get_auth_settings", lambda: settings)
    assert mcp_client.token_for_customer(7) == "tok-7"
    with pytest.raises(ValueError, match="no MCP token"):
        mcp_client.token_for_customer(8)


def test_confirmation_text_lists_arguments() -> None:
    assert confirmation_text("create_ticket", {"category": "billing"}) == (
        "Please confirm this action: create_ticket(category=billing)."
    )
