"""Standalone client for the Data MCP server, built only on the official MCP Python SDK.

It imports nothing from this project: any MCP client can reuse the server the same way.

    MCP_URL=http://127.0.0.1:8001/mcp MCP_TOKEN=<token> python client_demo.py
"""

import asyncio
import os

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main() -> None:
    url = os.environ.get("MCP_URL", "http://127.0.0.1:8001/mcp")
    token = os.environ["MCP_TOKEN"]
    # query_data waits on an LLM call and its retries: the default 5 s read timeout is too short.
    http_client = httpx2.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=httpx2.Timeout(120.0)
    )
    async with http_client, streamable_http_client(url, http_client=http_client) as streams:
        read, write = streams[0], streams[1]
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("TOOLS")
            for tool in tools.tools:
                print(f"- {tool.name}: {tool.description}")

            resources = await session.list_resources()
            print("RESOURCES")
            for resource in resources.resources:
                print(f"- {resource.uri}: {resource.description}")

            calls: list[tuple[str, dict[str, object]]] = [
                ("search_faq", {"query": "modes de paiement", "k": 2}),
                ("query_data", {"question": "Quel est le montant de ma dernière facture ?"}),
                ("create_ticket", {"category": "billing", "description": "Demo: invoice question"}),
            ]
            for name, arguments in calls:
                print(f"CALL {name} {arguments}")
                result = await session.call_tool(name, arguments)
                status = "error" if result.is_error else "ok"
                print(f"  -> {status}")
                for block in result.content:
                    print("  ", getattr(block, "text", block))


if __name__ == "__main__":
    asyncio.run(main())
