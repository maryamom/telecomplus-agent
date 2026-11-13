"""Human approval: the graph pauses before any write action and runs it only on `confirm`.

`approval_node` calls LangGraph `interrupt`, so the thread is saved by the checkpointer and waits.
`POST /confirm` resumes it with `Command(resume=decision)`. Any value other than `confirm` rejects
the action; a rejected or failed action is never retried.
"""

from typing import Any

from langgraph.types import interrupt

from agent.language import MESSAGES, Language
from agent.mcp_client import MCPToolError
from agent.state import GraphState
from agent.tool_client import ToolClient

CONFIRM = "confirm"
REJECT = "reject"


def confirmation_text(tool: str, args: dict[str, Any], language: Language = "en") -> str:
    """Fixed message shown to the customer while an action waits."""
    detail = ", ".join(f"{key}={value}" for key, value in sorted(args.items()))
    return MESSAGES["confirm"][language].format(action=f"{tool}({detail})")


async def approval_node(state: GraphState, client: ToolClient) -> dict[str, Any]:
    """Pause on the pending action; execute it only when the resume value is exactly `confirm`."""
    action = state.get("pending_action")
    if action is None:
        return {}
    decision = interrupt({"action": action.model_dump(mode="json")})
    if decision != CONFIRM:
        return {"pending_action": None, "results": {"action": {"rejected": True}}}
    try:
        done = await client.execute_action(action.id)
    except MCPToolError as exc:
        return {"pending_action": None, "results": {"action": {"error": str(exc)}}}
    return {
        "pending_action": None,
        "results": {"action": {"executed": True, "action": done.model_dump(mode="json")}},
    }


def after_action(state: GraphState) -> str:
    """Go to approval when the action agent stored a pending action."""
    return "approval" if state.get("pending_action") else "supervisor"
