"""State shared by the nodes of the LangGraph supervisor graph."""

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from common.contracts import ActionRequest, AgentAnswer, Session

Route = Literal["knowledge", "account", "action", "both", "synthesize", "refuse"]

MAX_STEPS = 6


def merge_results(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer: merge results by agent name, so parallel agents never overwrite each other."""
    return {**(left or {}), **(right or {})}


class GraphState(TypedDict, total=False):
    """Graph state. `session` is set by the API from authentication, never by a model."""

    messages: Annotated[list[AnyMessage], add_messages]
    session: Session
    plan: list[Route]
    results: Annotated[dict[str, Any], merge_results]
    pending_action: ActionRequest | None
    step_count: Annotated[int, operator.add]
    answer: AgentAnswer | None


def initial_state(session: Session, question: str) -> GraphState:
    """State for a new turn. `plan` and `results` start empty."""
    return {
        "messages": [HumanMessage(question)],
        "session": session,
        "plan": [],
        "results": {},
        "pending_action": None,
        "answer": None,
    }


def budget_left(state: GraphState, max_steps: int = MAX_STEPS) -> bool:
    """True while the graph may still run another step."""
    return state.get("step_count", 0) < max_steps
