import asyncio
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from agent.agents._common import contextual_question, history_text
from agent.graph import SupervisorDecision, build_graph
from agent.state import MAX_STEPS, GraphState, count_steps, initial_state
from common.contracts import Session
from tests.agent.test_agents import FakeClient
from tests.conftest import FakeLLM

SESSION = Session(customer_id=7)


def route(name: str) -> SupervisorDecision:
    return SupervisorDecision(route=name)  # type: ignore[arg-type]


def config(thread: str) -> Any:
    return {"configurable": {"thread_id": thread}}


def ask(graph: Any, thread: str, question: str) -> GraphState:
    out: GraphState = asyncio.run(graph.ainvoke(initial_state(SESSION, question), config(thread)))
    return out


def test_second_turn_uses_first_turn_context(fake_llm: FakeLLM) -> None:
    fake_llm.script(
        route("account"), route("synthesize"), "March: 20 EUR.",
        route("account"), route("synthesize"), "February: 18 EUR.",
    )  # fmt: skip
    client = FakeClient()
    graph = build_graph(client, checkpointer=MemorySaver())
    ask(graph, "t1", "What is my invoice for March?")
    second = ask(graph, "t1", "and last month?")

    queries = [c[1] for c in client.calls if c[0] == "query_data"]
    assert "What is my invoice for March?" in queries[1]
    assert queries[1].endswith("Current question: and last month?")
    assert second["answer"].text == "February: 18 EUR."
    assert [m.text for m in second["messages"] if isinstance(m, HumanMessage)] == [
        "What is my invoice for March?",
        "and last month?",
    ]
    # the router and the synthesizer of turn 2 also saw turn 1
    turn_two = fake_llm.calls[-3:]
    assert all("March: 20 EUR." in c["messages"][-1]["content"] for c in turn_two)


def test_threads_do_not_share_memory(fake_llm: FakeLLM) -> None:
    fake_llm.script(
        route("account"), route("synthesize"), "a",
        route("account"), route("synthesize"), "b",
    )  # fmt: skip
    client = FakeClient()
    graph = build_graph(client, checkpointer=MemorySaver())
    ask(graph, "t1", "invoice for March?")
    ask(graph, "t2", "and last month?")
    assert [c[1] for c in client.calls if c[0] == "query_data"][1] == "and last month?"


def test_step_budget_is_per_turn(fake_llm: FakeLLM) -> None:
    turns = MAX_STEPS  # more specialist steps in total than one turn may take
    for _ in range(turns):
        fake_llm.script(route("account"), route("synthesize"), "ok")
    client = FakeClient()
    graph = build_graph(client, checkpointer=MemorySaver())
    for _ in range(turns):
        state = ask(graph, "t1", "next?")
        assert state["results"]["account"]["rows"] == [[1]]
        assert state["step_count"] == 1
    assert len([c for c in client.calls if c[0] == "query_data"]) == turns


def test_count_steps_adds_and_resets() -> None:
    assert count_steps(2, 1) == 3
    assert count_steps(5, 0) == 0


def test_first_turn_has_no_history() -> None:
    state = initial_state(SESSION, "hello")
    assert history_text(state) == ""
    assert contextual_question(state) == "hello"


def test_history_keeps_only_the_last_previous_questions() -> None:
    messages = []
    for i in range(5):
        messages += [HumanMessage(f"q{i}"), AIMessage(f"a{i}")]
    state = initial_state(SESSION, "now")
    state["messages"] = [*messages, HumanMessage("now")]
    assert contextual_question(state) == "Previous questions: q2 | q3 | q4\nCurrent question: now"
    assert history_text(state).splitlines()[-1] == "Assistant: a4"
