import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from agent import mcp_client
from agent.mcp_client import DataMCPClient, MCPToolError, ToolSession

FAQ = {
    "source_file": "faq.pdf",
    "page": 2,
    "question": "How do I pay?",
    "content": "By card.",
    "score": 0.9,
}


class FakeSession:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self.calls.append((name, arguments))
        return self.result


def make_client(result: Any) -> tuple[DataMCPClient, FakeSession]:
    session = FakeSession(result)

    @asynccontextmanager
    async def open_session() -> AsyncIterator[ToolSession]:
        yield session

    return DataMCPClient(open_session), session


def ok(structured: Any = None, text: str | None = None) -> SimpleNamespace:
    content = [SimpleNamespace(text=text)] if text is not None else []
    return SimpleNamespace(is_error=False, structured_content=structured, content=content)


def test_search_faq_unwraps_result_list() -> None:
    client, session = make_client(ok({"result": [FAQ]}))
    passages = asyncio.run(client.search_faq("payment", k=2))
    assert passages[0].source_file == "faq.pdf"
    assert session.calls == [("search_faq", {"query": "payment", "k": 2})]


def test_query_data_sends_only_the_question() -> None:
    client, session = make_client(ok({"sql": "select 1", "rows": [[1]], "columns": ["a"]}))
    result = asyncio.run(client.query_data("last invoice?"))
    assert result.rows == [[1]]
    assert session.calls == [("query_data", {"question": "last invoice?"})]


def test_falls_back_to_text_block_json() -> None:
    client, _ = make_client(ok(text='{"id": "a1", "tool": "create_ticket", "status": "pending"}'))
    action = asyncio.run(client.propose_action("create_ticket", {"category": "billing"}))
    assert action.id == "a1" and action.status == "pending"


def test_tool_error_raises() -> None:
    error = SimpleNamespace(
        is_error=True, structured_content=None, content=[SimpleNamespace(text="boom")]
    )
    client, _ = make_client(error)
    with pytest.raises(MCPToolError, match="boom"):
        asyncio.run(client.query_data("x"))


def test_non_json_text_raises() -> None:
    client, _ = make_client(ok(text="not json"))
    with pytest.raises(MCPToolError):
        asyncio.run(client.call("search_faq", {}))


def test_empty_token_refused() -> None:
    with pytest.raises(ValueError):
        DataMCPClient.for_token("")


class _Ctx:
    async def __aenter__(self) -> "_Ctx":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


def test_token_is_sent_as_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeHttp(_Ctx):
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    class FakeStreams:
        def __init__(self, url: str, http_client: Any) -> None:
            seen["url"] = url

        async def __aenter__(self) -> tuple[None, None]:
            return None, None

        async def __aexit__(self, *exc: object) -> None:
            return None

    class FakeClientSession(_Ctx):
        def __init__(self, read: Any, write: Any) -> None: ...

        async def initialize(self) -> None:
            seen["initialized"] = True

    monkeypatch.setattr(mcp_client.httpx2, "AsyncClient", FakeHttp)
    monkeypatch.setattr(mcp_client, "streamable_http_client", FakeStreams)
    monkeypatch.setattr(mcp_client, "ClientSession", FakeClientSession)

    async def run() -> None:
        client = DataMCPClient.for_token("tok-1", url="http://x/mcp")
        async with client._open():
            pass

    asyncio.run(run())
    assert seen["headers"] == {"Authorization": "Bearer tok-1"}
    assert seen["url"] == "http://x/mcp" and seen["initialized"]
