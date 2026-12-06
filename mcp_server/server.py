"""Data MCP server: the only door to customer data and FAQ for every agent and client.

The customer id comes from `session_provider` (the authenticated session), never from a tool
argument. Write tools only record a `pending` request.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg
from mcp.server.mcpserver import MCPServer

from common import llm
from common.contracts import ActionRequest, FaqPassage, QueryResult, Session
from common.settings import get_settings
from data import index_faq
from mcp_server import actions
from sql_engine.api import answer_query
from sql_engine.context import DatabaseContext, load_context
from sql_engine.execute import json_native

DEFAULT_CONTEXT = Path(__file__).parents[1] / "context" / "telecomplus.yaml"
MAX_FAQ_RESULTS = 10
SessionProvider = Callable[[], Session]

ACCOUNT_SUMMARY = (
    "Summarise my account: current subscription and plan, the last three invoices with "
    "their payment status, and my usage last month. Use query_data for each part and "
    "quote the numbers it returns."
)


def query_data(
    question: str, session: Session, context_path: Path = DEFAULT_CONTEXT
) -> QueryResult:
    """Answer a question about the session customer's own data with a validated read-only query.

    Rows go out in JSON-native form (`json_native`): over the MCP transport a `Decimal` would
    otherwise turn into text, and `34.99` would reach the client as `"34.99"`.
    """
    result = answer_query(question, session, context_path)
    rows = [[json_native(value) for value in row] for row in result.rows]
    return result.model_copy(update={"rows": rows})


def search_faq(query: str, k: int = 3) -> list[FaqPassage]:
    """The `k` FAQ passages closest to `query` (1 to 10)."""
    if not 1 <= k <= MAX_FAQ_RESULTS:
        raise ValueError(f"k must be between 1 and {MAX_FAQ_RESULTS}")
    if not query.strip():
        raise ValueError("empty query")
    vector = llm.embed_query(query)
    with psycopg.connect(get_settings().database_url_ro) as conn:
        return index_faq.search_by_vector(conn, vector, k)


def create_ticket(category: str, description: str, session: Session) -> ActionRequest:
    args = actions.TicketArgs.model_validate({"category": category, "description": description})
    return actions.insert_pending(
        get_settings().database_url, session.customer_id, "create_ticket", args.model_dump()
    )


def request_plan_change(plan_id: int, session: Session) -> ActionRequest:
    args = actions.PlanChangeArgs.model_validate({"plan_id": plan_id})
    return actions.insert_pending(
        get_settings().database_url, session.customer_id, "request_plan_change", args.model_dump()
    )


def schedule_callback(slot: str, session: Session) -> ActionRequest:
    args = actions.CallbackArgs(slot=actions.parse_slot(slot))
    return actions.insert_pending(
        get_settings().database_url,
        session.customer_id,
        "schedule_callback",
        args.model_dump(mode="json"),
    )


def schema_catalog(context: DatabaseContext) -> str:
    """Tables and columns the assistant may query, without sample values (they can be personal)."""
    lines: list[str] = []
    for name in context.policy.allowed_tables:
        table = context.table(name)
        if table is None:
            continue
        lines.append(f"{table.name}: {table.description}")
        lines.extend(f"  - {c.name} ({c.type}): {c.description}" for c in table.columns)
    return "\n".join(lines)


def glossary_text(context: DatabaseContext) -> str:
    return "\n".join(f"{g.term}: {g.definition}" for g in context.glossary)


def create_server(
    session_provider: SessionProvider, context_path: Path = DEFAULT_CONTEXT
) -> MCPServer[Any]:
    """Build the server. `session_provider` returns the session of the current request."""
    server: MCPServer[Any] = MCPServer(
        "telecomplus-data",
        instructions=(
            "Customer data and FAQ of the TelecomPlus operator. Data tools only see the "
            "authenticated customer. Write tools record a pending request that the customer "
            "must confirm."
        ),
    )

    @server.tool(
        name="query_data",
        description=(
            "Answer a question about the authenticated customer's own account (subscription, "
            "invoices, usage) in natural language. Returns the SQL that ran and its rows; "
            "quote the rows, never recompute them."
        ),
    )
    def query_data_tool(question: str) -> QueryResult:
        return query_data(question, session_provider(), context_path)

    @server.tool(
        name="search_faq",
        description=(
            "Search the public FAQ and plan catalogue. Returns the k closest passages "
            "(k from 1 to 10) with source file and page."
        ),
    )
    def search_faq_tool(query: str, k: int = 3) -> list[FaqPassage]:
        return search_faq(query, k)

    @server.tool(
        name="create_ticket",
        description=(
            "Request a support ticket. Records a pending request; nothing happens until the "
            "customer confirms. category: billing, technical, contract or other."
        ),
    )
    def create_ticket_tool(category: actions.TicketCategory, description: str) -> ActionRequest:
        return create_ticket(category, description, session_provider())

    @server.tool(
        name="request_plan_change",
        description=(
            "Request a change to the plan with this forfait_id. Records a pending request; "
            "nothing changes until the customer confirms."
        ),
    )
    def request_plan_change_tool(plan_id: int) -> ActionRequest:
        return request_plan_change(plan_id, session_provider())

    @server.tool(
        name="schedule_callback",
        description=(
            "Request a call back at an ISO 8601 date and time with UTC offset, e.g. "
            "2026-03-02T14:00:00+01:00. Records a pending request; the customer must confirm."
        ),
    )
    def schedule_callback_tool(slot: str) -> ActionRequest:
        return schedule_callback(slot, session_provider())

    @server.resource(
        "telecomplus://schema",
        description="Catalog of the queryable tables.",
        mime_type="text/plain",
    )
    def schema_resource() -> str:
        return schema_catalog(load_context(context_path))

    @server.resource(
        "telecomplus://glossary",
        description="Business terms and definitions.",
        mime_type="text/plain",
    )
    def glossary_resource() -> str:
        return glossary_text(load_context(context_path))

    @server.prompt(name="account_summary", description="Summarise the customer's account.")
    def account_summary() -> str:
        return ACCOUNT_SUMMARY

    return server
