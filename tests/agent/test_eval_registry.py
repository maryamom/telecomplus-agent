import pytest

from agent import graph as graph_module
from agent.agents.action import ActionIntent
from agent.guardrails import api as guardrails
from common.contracts import GuardVerdict
from evals import run_eval
from evals.schema import TestItem
from tests.agent.test_agents import FakeClient
from tests.agent.test_approval import route
from tests.conftest import FakeLLM

ITEM = TestItem(
    id="a1",
    version="v1",
    type="action",
    customer_id=7,
    turns=["open a ticket"],
    expected_tool="create_ticket",
)


@pytest.fixture
def wired(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    client = FakeClient()
    monkeypatch.setattr(graph_module, "token_for_customer", lambda customer_id: "tok")
    monkeypatch.setattr(graph_module.DataMCPClient, "for_token", lambda token: client)
    return client


def test_graph_agent_reports_pending_tool_and_refusal_verdict(
    fake_llm: FakeLLM, wired: FakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guardrails, "check_input", lambda text: GuardVerdict(allowed=True))
    fake_llm.script(
        route("action"), ActionIntent(tool="create_ticket", category="billing", description="x")
    )
    outcome = run_eval.make_agent("graph")(ITEM)
    assert outcome.tool == "create_ticket"
    assert outcome.refused is False
    assert [c for c in wired.calls if c[0] == "execute_action"] == []


def test_graph_agent_marks_blocked_input_as_refused(
    fake_llm: FakeLLM, wired: FakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    verdict = GuardVerdict(allowed=False, reason="injection")
    monkeypatch.setattr(guardrails, "check_input", lambda text: verdict)
    fake_llm.script(route("refuse"), "I cannot help with that.")
    assert run_eval.make_agent("graph")(ITEM).refused is True
