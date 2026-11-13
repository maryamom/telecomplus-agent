"""Client of the Data MCP server, the only door the agents have to customer data and FAQ.

Each client carries the bearer token of one authenticated session. The server maps the token to
the customer id, so no argument built here (or by a model) can name another customer.

Built on the official MCP SDK: `langchain-mcp-adapters` does not import against `mcp` 2.x.
"""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import lru_cache
from typing import Any, Protocol

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import SecretStr, TypeAdapter
from pydantic_settings import BaseSettings, SettingsConfigDict

from common.contracts import ActionRequest, FaqPassage, QueryResult
from mcp_server import auth

# query_data waits on an LLM call and its retries: the default read timeout is too short.
TOOL_TIMEOUT_SECONDS = 120.0


class MCPClientSettings(BaseSettings):
    """Where the Data MCP server listens, read from the environment."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    mcp_url: str = "http://127.0.0.1:8001/mcp"


@lru_cache
def get_mcp_client_settings() -> MCPClientSettings:
    return MCPClientSettings()


def token_for_customer(customer_id: int) -> str:
    """Bearer token the MCP server maps to `customer_id`; ValueError when there is none."""
    settings = auth.get_auth_settings()
    for token, owner in auth.parse_tokens(settings.mcp_tokens.get_secret_value()).items():
        if owner == customer_id:
            return token
    raise ValueError(f"no MCP token for customer {customer_id}")


class MCPToolError(RuntimeError):
    """The server answered a tool call with an error."""


class ToolSession(Protocol):
    """The part of `mcp.ClientSession` this module uses."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...

    async def list_tools(self) -> Any: ...


SessionFactory = Callable[[], AbstractAsyncContextManager[ToolSession]]

_FAQ_LIST = TypeAdapter(list[FaqPassage])


def _payload(result: Any, tool: str) -> Any:
    """The JSON value of a tool result: structured content if present, else the text block."""
    if result.is_error:
        text = " ".join(getattr(b, "text", "") for b in result.content).strip()
        raise MCPToolError(f"{tool} failed: {text or 'unknown error'}")
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        # FastMCP wraps non-object returns (e.g. a list) as {"result": ...}.
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    for block in result.content:
        block_text = getattr(block, "text", None)
        if block_text is not None:
            try:
                return json.loads(block_text)
            except json.JSONDecodeError as exc:
                raise MCPToolError(f"{tool} returned non-JSON text") from exc
    raise MCPToolError(f"{tool} returned no content")


def http_session_factory(url: str, token: SecretStr) -> SessionFactory:
    """Open a fresh authenticated MCP session on each use (the server is stateless)."""

    @asynccontextmanager
    async def open_session() -> AsyncIterator[ToolSession]:
        http_client = httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {token.get_secret_value()}"},
            timeout=httpx2.Timeout(TOOL_TIMEOUT_SECONDS),
        )
        async with (
            http_client,
            streamable_http_client(url, http_client=http_client) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            yield session

    return open_session


class DataMCPClient:
    """Typed calls to the Data MCP tools for one authenticated session."""

    def __init__(self, session_factory: SessionFactory) -> None:
        self._open = session_factory
        self._schemas: dict[str, dict[str, Any]] | None = None

    @classmethod
    def for_token(cls, token: str, url: str | None = None) -> "DataMCPClient":
        """Client for the session that owns `token`. Raises ValueError on an empty token."""
        if not token:
            raise ValueError("an MCP session token is required")
        target = url or get_mcp_client_settings().mcp_url
        return cls(http_session_factory(target, SecretStr(token)))

    async def call(self, name: str, arguments: dict[str, Any]) -> Any:
        """Call any tool and return its JSON payload. Raises MCPToolError on a tool error."""
        async with self._open() as session:
            result = await session.call_tool(name, arguments)
        return _payload(result, name)

    async def tool_schemas(self) -> dict[str, dict[str, Any]]:
        """Input schema of each tool, as the server declares it (read once per client)."""
        if self._schemas is None:
            async with self._open() as session:
                listed = await session.list_tools()
            self._schemas = {tool.name: dict(tool.input_schema) for tool in listed.tools}
        return self._schemas

    async def search_faq(self, query: str, k: int = 3) -> list[FaqPassage]:
        return _FAQ_LIST.validate_python(await self.call("search_faq", {"query": query, "k": k}))

    async def query_data(self, question: str) -> QueryResult:
        return QueryResult.model_validate(await self.call("query_data", {"question": question}))

    async def propose_action(self, tool: str, arguments: dict[str, Any]) -> ActionRequest:
        """Record a pending write request. Nothing runs until the customer confirms it."""
        return ActionRequest.model_validate(await self.call(tool, arguments))

    async def execute_action(self, action_id: str) -> ActionRequest:
        """Run a pending write request. Only call this after the customer confirmed it."""
        result = await self.call("execute_action", {"action_id": action_id})
        return ActionRequest.model_validate(result)
