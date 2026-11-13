"""Action agent: turns a request into an `ActionRequest` and stores it as pending.

Nothing is executed here. The MCP write tools only record a pending request; the graph asks the
customer to confirm before anything runs.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from agent.agents._common import last_question, result_update
from agent.mcp_client import MCPToolError
from agent.state import GraphState
from agent.tool_client import ToolClient
from common import llm

NAME = "action"

PROMPT = (
    "You turn a telecom customer's request into one support action. Choose the tool:\n"
    "- create_ticket: needs category (billing, technical, contract, other) and a description.\n"
    "- request_plan_change: needs plan_id, the number of the target plan.\n"
    "- schedule_callback: needs slot, an ISO 8601 date and time with UTC offset.\n"
    "- none: the request is not one of these, or a needed value is missing.\n"
    "Never invent a value the customer did not give."
)


class ActionIntent(BaseModel):
    """Structured output of the action model."""

    tool: Literal["create_ticket", "request_plan_change", "schedule_callback", "none"]
    category: Literal["billing", "technical", "contract", "other"] | None = None
    description: str | None = None
    plan_id: int | None = Field(default=None, gt=0)
    slot: datetime | None = None
    reason: str | None = None


def intent_to_args(intent: ActionIntent) -> dict[str, Any] | None:
    """Tool arguments for the intent, or None when a required value is missing."""
    if intent.tool == "create_ticket" and intent.category and intent.description:
        return {"category": intent.category, "description": intent.description}
    if intent.tool == "request_plan_change" and intent.plan_id:
        return {"plan_id": intent.plan_id}
    if intent.tool == "schedule_callback" and intent.slot and intent.slot.tzinfo:
        return {"slot": intent.slot.isoformat()}
    return None


def fit_to_schema(
    args: dict[str, Any], schema: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """Arguments restricted to the properties the MCP tool declares, and an error or None.

    The schema is the one the server publishes, so a renamed or new argument is caught here
    instead of by a failed call. Unknown names are dropped; a missing required value or a value
    outside an enum is an error.
    """
    properties: dict[str, Any] = schema.get("properties", {})
    fitted = {key: value for key, value in args.items() if key in properties}
    for key in schema.get("required", []):
        if key not in fitted:
            return fitted, f"the tool needs the argument {key!r}"
    for key, value in fitted.items():
        allowed = properties[key].get("enum")
        if allowed is not None and value not in allowed:
            return fitted, f"{key!r} must be one of {allowed}"
    return fitted, None


def _failure(message: str) -> dict[str, Any]:
    return result_update(NAME, {"error": message})


async def run_action(state: GraphState, client: ToolClient) -> dict[str, Any]:
    """State update: `pending_action` and `results["action"]`, or an error and no action."""
    question = last_question(state)
    if not question:
        return _failure("no request to act on")
    try:
        intent = llm.complete(
            "router",
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": question}],
            ActionIntent,
        )
    except ValidationError:
        return _failure("could not understand the requested action")
    args = intent_to_args(intent)
    if args is None:
        return _failure(intent.reason or "the request is missing details needed for an action")
    try:
        schema = (await client.tool_schemas()).get(intent.tool)
        if schema is None:
            return _failure(f"the server has no tool {intent.tool!r}")
        args, problem = fit_to_schema(args, schema)
        if problem:
            return _failure(problem)
        request = await client.propose_action(intent.tool, args)
    except MCPToolError as exc:
        return _failure(str(exc))
    update = result_update(
        NAME, {"pending_action": request.model_dump(), "awaiting_confirmation": True}
    )
    update["pending_action"] = request
    return update
