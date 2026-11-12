import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agent.state import GraphState, budget_left, initial_state, merge_results
from common.contracts import ActionRequest, Session


def test_initial_state_is_empty_and_keeps_session() -> None:
    state = initial_state(Session(customer_id=7), "Hello")
    assert state["session"].customer_id == 7
    assert state["results"] == {}
    assert state["pending_action"] is None
    assert state.get("step_count", 0) == 0


def test_session_rejects_text_customer_id() -> None:
    with pytest.raises(ValidationError):
        Session(customer_id="7")  # type: ignore[arg-type]


def test_merge_results_keeps_both_agents() -> None:
    assert merge_results({"knowledge": 1}, {"account": 2}) == {"knowledge": 1, "account": 2}
    assert merge_results(None, {"a": 1}) == {"a": 1}


def test_budget_stops_at_six_steps() -> None:
    assert budget_left({"step_count": 5})
    assert not budget_left({"step_count": 6})
    assert budget_left({})


def test_reducers_work_inside_a_graph() -> None:
    def a(_: GraphState) -> GraphState:
        return {"results": {"knowledge": "k"}, "step_count": 1, "messages": [AIMessage("x")]}

    def b(_: GraphState) -> GraphState:
        return {"results": {"account": "c"}, "step_count": 1}

    g = StateGraph(GraphState)
    g.add_node("a", a)
    g.add_node("b", b)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    out = g.compile().invoke(initial_state(Session(customer_id=1), "hi"))
    assert out["results"] == {"knowledge": "k", "account": "c"}
    assert out["step_count"] == 2
    assert [type(m) for m in out["messages"]] == [HumanMessage, AIMessage]


def test_pending_action_holds_an_action_request() -> None:
    action = ActionRequest(id="a1", tool="create_ticket")
    state: GraphState = {"pending_action": action}
    assert state["pending_action"] is action
