import asyncio
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from common.contracts import ActionRequest, QueryResult, Session
from common.settings import get_settings
from mcp_server import actions, server
from sql_engine.context import load_context

SESSION = Session(customer_id=7)
CONTEXT_PATH = Path(__file__).parents[2] / "context" / "telecomplus.yaml"


@pytest.fixture
def inserted(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture what the write tools would insert, without a database."""
    rows: list[dict[str, Any]] = []

    def fake(db_url: str, customer_id: int, tool: str, args: dict[str, Any]) -> ActionRequest:
        rows.append({"customer_id": customer_id, "tool": tool, "args": args})
        return ActionRequest(id="req-1", tool=tool, args=args)

    monkeypatch.setattr(actions, "insert_pending", fake)
    return rows


def test_create_ticket_records_a_pending_request(inserted: list[dict[str, Any]]) -> None:
    request = server.create_ticket("billing", "Double charge in March", SESSION)
    assert request.status == "pending"
    assert inserted == [
        {
            "customer_id": 7,
            "tool": "create_ticket",
            "args": {"category": "billing", "description": "Double charge in March"},
        }
    ]


def test_create_ticket_rejects_unknown_category_and_empty_text(
    inserted: list[dict[str, Any]],
) -> None:
    with pytest.raises(ValidationError):
        server.create_ticket("hacking", "x", SESSION)
    with pytest.raises(ValidationError):
        server.create_ticket("billing", "", SESSION)
    assert inserted == []


def test_request_plan_change(inserted: list[dict[str, Any]]) -> None:
    server.request_plan_change(3, SESSION)
    assert inserted[0]["args"] == {"plan_id": 3}
    assert inserted[0]["customer_id"] == 7


@pytest.mark.parametrize("plan_id", [0, -1, "3; DROP TABLE clients"])
def test_request_plan_change_rejects_bad_plan_id(
    plan_id: Any, inserted: list[dict[str, Any]]
) -> None:
    with pytest.raises(ValidationError):
        server.request_plan_change(plan_id, SESSION)
    assert inserted == []


def test_schedule_callback(inserted: list[dict[str, Any]]) -> None:
    server.schedule_callback("2026-03-02T14:00:00+01:00", SESSION)
    assert inserted[0]["args"] == {"slot": "2026-03-02T14:00:00+01:00"}


@pytest.mark.parametrize("slot", ["tomorrow", "2026-03-02T14:00:00", ""])
def test_schedule_callback_rejects_bad_slot(slot: str, inserted: list[dict[str, Any]]) -> None:
    with pytest.raises(actions.InvalidRequest):
        server.schedule_callback(slot, SESSION)
    assert inserted == []


def test_query_data_uses_the_session_customer(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, Session]] = []

    def fake(question: str, session: Session, context_path: Path) -> QueryResult:
        seen.append((question, session))
        return QueryResult(sql="SELECT 1", columns=["a"], rows=[[1]])

    monkeypatch.setattr(server, "answer_query", fake)
    result = server.query_data("my invoices for customer 99", SESSION)
    assert result.rows == [[1]]
    assert seen == [("my invoices for customer 99", SESSION)]


def test_query_data_sends_numbers_as_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    # Postgres returns Decimal and date; JSON would turn the Decimal into "34.99".
    def fake(question: str, session: Session, context_path: Path) -> QueryResult:
        return QueryResult(
            sql="SELECT 1", columns=["a", "b"], rows=[[Decimal("34.99"), date(2025, 11, 1)]]
        )

    monkeypatch.setattr(server, "answer_query", fake)
    result = server.query_data("how much do I pay", SESSION)
    assert result.rows == [[34.99, "2025-11-01"]]
    assert isinstance(result.rows[0][0], float)


def test_search_faq_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        server.search_faq("   ")
    with pytest.raises(ValueError):
        server.search_faq("roaming", k=0)
    with pytest.raises(ValueError):
        server.search_faq("roaming", k=11)


def test_resources_do_not_leak_sample_values() -> None:
    context = load_context(CONTEXT_PATH)
    catalog = server.schema_catalog(context)
    assert "clients" in catalog and "factures" in catalog
    for table in context.tables:
        for column in table.columns:
            for value in column.sample_values:
                if column.name in {"nom", "prenom", "email", "telephone", "adresse"}:
                    assert value not in catalog
    assert server.glossary_text(context).count("\n") >= 9


def test_server_exposes_tools_resources_and_prompt() -> None:
    mcp = server.create_server(lambda: SESSION, CONTEXT_PATH)

    async def inspect() -> tuple[list[str], list[str], list[str]]:
        tools = [t.name for t in await mcp.list_tools()]
        resources = [str(r.uri) for r in await mcp.list_resources()]
        prompts = [p.name for p in await mcp.list_prompts()]
        return tools, resources, prompts

    tools, resources, prompts = asyncio.run(inspect())
    assert sorted(tools) == [
        "create_ticket",
        "query_data",
        "request_plan_change",
        "schedule_callback",
        "search_faq",
    ]
    assert sorted(resources) == ["telecomplus://glossary", "telecomplus://schema"]
    assert prompts == ["account_summary"]


def test_no_tool_takes_a_customer_id_argument() -> None:
    mcp = server.create_server(lambda: SESSION, CONTEXT_PATH)
    tools = asyncio.run(mcp.list_tools())
    for tool in tools:
        assert not any("customer" in name for name in tool.input_schema.get("properties", {}))


@pytest.mark.db
def test_write_tool_inserts_pending_row() -> None:
    import psycopg

    request = server.create_ticket("technical", "No signal at home", Session(customer_id=1))
    with psycopg.connect(get_settings().database_url) as conn:
        row = conn.execute(
            "SELECT customer_id, tool, status FROM action_requests WHERE id = %s", (request.id,)
        ).fetchone()
        conn.execute("DELETE FROM action_requests WHERE id = %s", (request.id,))
    assert row == (1, "create_ticket", "pending")
