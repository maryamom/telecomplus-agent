import asyncio
import uuid
from typing import Any

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

from agent.agents.action import ActionIntent
from agent.approval import CONFIRM
from agent.graph import SupervisorDecision, build_graph
from agent.state import initial_state
from common.contracts import Session
from common.settings import get_settings
from tests.agent.test_agents import FakeClient
from tests.conftest import FakeLLM

INTENT = ActionIntent(tool="create_ticket", category="billing", description="wrong bill")


@pytest.mark.db
def test_paused_thread_survives_a_new_saver(fake_llm: FakeLLM) -> None:
    """Two separate saver connections stand for a process restart between chat and confirm."""
    url = get_settings().database_url
    config: Any = {"configurable": {"thread_id": f"test-{uuid.uuid4().hex}"}}
    client = FakeClient()

    async def scenario() -> list[str]:
        async with AsyncPostgresSaver.from_conn_string(url) as saver:
            await saver.setup()
            graph = build_graph(client, checkpointer=saver)
            fake_llm.script(SupervisorDecision(route="action"), INTENT)
            await graph.ainvoke(initial_state(Session(customer_id=7), "open a ticket"), config)
        assert [c[0] for c in client.calls] == ["create_ticket"]
        async with AsyncPostgresSaver.from_conn_string(url) as saver:
            graph = build_graph(client, checkpointer=saver)
            snapshot = await graph.aget_state(config)
            assert snapshot.next == ("approval",)
            fake_llm.script(SupervisorDecision(route="synthesize"), "Done.")
            await graph.ainvoke(Command(resume=CONFIRM), config)
        return [c[0] for c in client.calls]

    assert asyncio.run(scenario()) == ["create_ticket", "execute_action"]
