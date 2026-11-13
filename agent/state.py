"""State shared by the nodes of the LangGraph supervisor graph."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

from common.contracts import ActionRequest, AgentAnswer, Session

Route = Literal["knowledge", "account", "action", "both", "synthesize", "refuse"]

MAX_STEPS = 6


def merge_results(left: dict[str, Any] | None, right: dict[str, Any] | None) -> dict[str, Any]:
    """Reducer: merge results by agent name, so parallel agents never overwrite each other.

    An empty update clears them: `initial_state` sends one, because a thread keeps its state
    between turns. No agent ever sends an empty result.
    """
    if not right:
        return {}
    return {**(left or {}), **right}


def count_steps(left: int, right: int) -> int:
    """Reducer: add steps. A zero resets the count: `initial_state` sends one at each new turn."""
    return left + right if right else 0


class GraphState(TypedDict, total=False):
    """Graph state. `session` is set by the API from authentication, never by a model."""

    messages: Annotated[list[AnyMessage], add_messages]
    session: Session
    plan: list[Route]
    results: Annotated[dict[str, Any], merge_results]
    pending_action: ActionRequest | None
    step_count: Annotated[int, count_steps]
    answer: AgentAnswer | None


def initial_state(session: Session, question: str) -> GraphState:
    """State for a new turn. On an existing thread `messages` are appended to the earlier ones."""
    return {
        "messages": [HumanMessage(question)],
        "session": session,
        "plan": [],
        "results": {},
        "pending_action": None,
        "step_count": 0,
        "answer": None,
    }


def budget_left(state: GraphState, max_steps: int = MAX_STEPS) -> bool:
    """True while the graph may still run another step."""
    return state.get("step_count", 0) < max_steps


class GraphAnswer(AgentAnswer):
    """Answer of the graph with what it relied on: the SQL, its rows and the retrieved text.

    The evaluation adapter reads these fields; the API only exposes `AgentAnswer`.
    """

    sql: str | None = None
    rows: list[list[Any]] | None = None
    evidence: str = ""
