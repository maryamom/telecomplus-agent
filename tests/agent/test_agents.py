import asyncio
from typing import Any

from langchain_core.messages import HumanMessage

from agent.agents.account import run_account
from agent.agents.action import ActionIntent, run_action
from agent.agents.knowledge import run_knowledge
from agent.mcp_client import MCPToolError
from agent.state import GraphState, initial_state
from common.contracts import ActionRequest, FaqPassage, QueryResult, Session
from tests.conftest import FakeLLM

SERVER_SCHEMAS: dict[str, dict[str, Any]] = {
    "create_ticket": {
        "properties": {
            "category": {"enum": ["billing", "technical", "contract", "other"]},
            "description": {"type": "string"},
        },
        "required": ["category", "description"],
    },
    "request_plan_change": {
        "properties": {"plan_id": {"type": "integer"}},
        "required": ["plan_id"],
    },
    "schedule_callback": {"properties": {"slot": {"type": "string"}}, "required": ["slot"]},
}


class FakeClient:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, Any]] = []

    async def search_faq(self, query: str, k: int = 3) -> list[FaqPassage]:
        self.calls.append(("search_faq", query))
        if self.fail:
            raise MCPToolError("search_faq failed: down")
        return [
            FaqPassage(source_file="faq.pdf", page=2, question="Pay?", content="By card.", score=1)
        ]

    async def query_data(self, question: str) -> QueryResult:
        self.calls.append(("query_data", question))
        if self.fail:
            raise MCPToolError("query_data failed: down")
        return QueryResult(sql="SELECT 1", columns=["n"], rows=[[1]])

    async def propose_action(self, tool: str, arguments: dict[str, Any]) -> ActionRequest:
        self.calls.append((tool, arguments))
        if self.fail:
            raise MCPToolError(f"{tool} failed: down")
        return ActionRequest(id="a1", tool=tool, args=arguments)

    async def tool_schemas(self) -> dict[str, dict[str, Any]]:
        return SERVER_SCHEMAS

    async def execute_action(self, action_id: str) -> ActionRequest:
        self.calls.append(("execute_action", action_id))
        if self.fail:
            raise MCPToolError("execute_action failed: down")
        return ActionRequest(id=action_id, tool="create_ticket", status="confirmed")


def state_for(question: str) -> GraphState:
    return initial_state(Session(customer_id=7), question)


def test_knowledge_returns_passages_with_sources() -> None:
    client = FakeClient()
    update = asyncio.run(run_knowledge(state_for("how to pay?"), client))
    result = update["results"]["knowledge"]
    assert result["sources"] == ["faq.pdf, p.2"]
    assert result["passages"][0]["content"] == "By card."
    assert update["step_count"] == 1
    assert client.calls == [("search_faq", "how to pay?")]


def test_knowledge_reports_tool_error() -> None:
    update = asyncio.run(run_knowledge(state_for("q"), FakeClient(fail=True)))
    assert "down" in update["results"]["knowledge"]["error"]


def test_knowledge_without_question_skips_the_tool() -> None:
    client = FakeClient()
    state: GraphState = {"messages": [], "session": Session(customer_id=7)}
    update = asyncio.run(run_knowledge(state, client))
    assert "error" in update["results"]["knowledge"]
    assert client.calls == []


def test_account_returns_query_result() -> None:
    update = asyncio.run(run_account(state_for("my invoices"), FakeClient()))
    result = update["results"]["account"]
    assert result["sql"] == "SELECT 1"
    assert result["rows"] == [[1]]


def test_account_reports_tool_error() -> None:
    update = asyncio.run(run_account(state_for("q"), FakeClient(fail=True)))
    assert "error" in update["results"]["account"]


def test_account_uses_latest_question() -> None:
    client = FakeClient()
    state = state_for("first")
    state["messages"] = [*state["messages"], HumanMessage("and last month?")]
    asyncio.run(run_account(state, client))
    assert client.calls == [
        ("query_data", "Previous questions: first\nCurrent question: and last month?")
    ]


def test_action_stores_pending_ticket(fake_llm: FakeLLM) -> None:
    fake_llm.script(
        ActionIntent(tool="create_ticket", category="billing", description="Double charge")
    )
    client = FakeClient()
    update = asyncio.run(run_action(state_for("open a ticket, I was charged twice"), client))
    pending = update["pending_action"]
    assert pending.tool == "create_ticket" and pending.status == "pending"
    expected_args = {"category": "billing", "description": "Double charge"}
    assert client.calls == [("create_ticket", expected_args)]
    assert update["results"]["action"]["awaiting_confirmation"] is True
    assert fake_llm.calls[0]["messages"][1]["content"] == "open a ticket, I was charged twice"


def test_action_missing_details_proposes_nothing(fake_llm: FakeLLM) -> None:
    fake_llm.script(ActionIntent(tool="request_plan_change", reason="which plan?"))
    client = FakeClient()
    update = asyncio.run(run_action(state_for("change my plan"), client))
    assert "pending_action" not in update
    assert update["results"]["action"]["error"] == "which plan?"
    assert client.calls == []


def test_action_callback_slot_needs_utc_offset(fake_llm: FakeLLM) -> None:
    fake_llm.script(ActionIntent(tool="schedule_callback", slot="2026-03-02T14:00:00"))
    client = FakeClient()
    update = asyncio.run(run_action(state_for("call me"), client))
    assert "pending_action" not in update
    assert client.calls == []


def test_action_unparseable_model_output(fake_llm: FakeLLM) -> None:
    fake_llm.script('{"tool": "drop_database"}')
    update = asyncio.run(run_action(state_for("x"), FakeClient()))
    assert "pending_action" not in update
    assert "error" in update["results"]["action"]


def test_action_tool_error_leaves_nothing_pending(fake_llm: FakeLLM) -> None:
    fake_llm.script(ActionIntent(tool="request_plan_change", plan_id=3))
    update = asyncio.run(run_action(state_for("switch to plan 3"), FakeClient(fail=True)))
    assert "pending_action" not in update
    assert "down" in update["results"]["action"]["error"]
