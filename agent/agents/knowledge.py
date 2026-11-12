"""Knowledge agent: finds FAQ passages for the question through the MCP `search_faq` tool."""

from typing import Any

from agent.agents._common import contextual_question, last_question, result_update
from agent.mcp_client import MCPToolError
from agent.state import GraphState
from agent.tool_client import ToolClient

NAME = "knowledge"
PASSAGES = 3


def source_label(source_file: str, page: int) -> str:
    return f"{source_file}, p.{page}"


async def run_knowledge(state: GraphState, client: ToolClient) -> dict[str, Any]:
    """State update with `results["knowledge"]`: passages and their sources, or an error."""
    if not last_question(state):
        return result_update(NAME, {"error": "no question to search for"})
    try:
        passages = await client.search_faq(contextual_question(state), k=PASSAGES)
    except MCPToolError as exc:
        return result_update(NAME, {"error": str(exc)})
    return result_update(
        NAME,
        {
            "passages": [p.model_dump() for p in passages],
            "sources": [source_label(p.source_file, p.page) for p in passages],
        },
    )
