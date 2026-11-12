"""Account agent: answers from the customer's own data through the MCP `query_data` tool.

The customer is identified by the token of the MCP client, never by anything built here.
"""

from typing import Any

from agent.agents._common import contextual_question, last_question, result_update
from agent.mcp_client import MCPToolError
from agent.state import GraphState
from agent.tool_client import ToolClient

NAME = "account"


async def run_account(state: GraphState, client: ToolClient) -> dict[str, Any]:
    """State update with `results["account"]`: the SQL that ran and its rows, or an error."""
    if not last_question(state):
        return result_update(NAME, {"error": "no question to answer"})
    try:
        result = await client.query_data(contextual_question(state))
    except MCPToolError as exc:
        return result_update(NAME, {"error": str(exc)})
    return result_update(NAME, result.model_dump())
