"""Interface the agents need from the MCP client, so tests can pass a small fake."""

from typing import Any, Protocol

from common.contracts import ActionRequest, FaqPassage, QueryResult


class ToolClient(Protocol):
    async def search_faq(self, query: str, k: int = 3) -> list[FaqPassage]: ...

    async def query_data(self, question: str) -> QueryResult: ...

    async def propose_action(self, tool: str, arguments: dict[str, Any]) -> ActionRequest: ...

    async def tool_schemas(self) -> dict[str, dict[str, Any]]:
        """JSON input schema of every tool the server offers, by tool name."""
        ...

    async def execute_action(self, action_id: str) -> ActionRequest: ...
