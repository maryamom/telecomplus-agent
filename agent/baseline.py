"""Reference agent: one LLM (role `synthesizer`) with function calling and two tools.

Usage: `uv run python -m agent.baseline "question" --customer <id>`

`search_faq(query)` searches the FAQ index; `run_sql(query)` runs one SELECT on the read-only
`agent_ro` connection. The model gets at most `MAX_TOOL_CALLS` tool calls, then must answer.

This agent exists to be measured and beaten (PLAN Phase 0), so it stays simple. Its SQL guard is
a stopgap until `sql_engine.validate` and `sql_engine.isolate` exist: the model's query runs as a
subquery under CTEs that shadow every customer table with only the session customer's rows, and
text that could reach the real tables (schema names, `;`, dynamic SQL functions) is refused.
"""

import argparse
import json
import re
from collections.abc import Sequence
from typing import Any, Protocol

import litellm
import psycopg
from psycopg import sql

from common import llm
from common.contracts import AgentAnswer, FaqPassage, QueryResult, Session
from common.settings import get_settings
from data import index_faq
from data.load_postgres import TABLES, Table

MAX_TOOL_CALLS = 5
MAX_ROWS = 50
FAQ_RESULTS = 3
STATEMENT_TIMEOUT_MS = 5000
CUSTOMER_COLUMN = "client_id"

# Text that could reach a table without going through the customer CTEs, or run other SQL.
FORBIDDEN_SQL = re.compile(
    r";|\bu&|\b(public|pg_\w*|information_schema|\w*_to_xml\w*|ts_stat|ts_rewrite|dblink\w*|lo_\w*|"
    r"set_config|current_setting|copy|execute|prepare|do)\b",
    re.IGNORECASE,
)
READ_QUERY = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_faq",
            "description": "Search the TelecomPlus FAQ (billing, plans, roaming, phones, support).",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What to look for."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": (
                "Run one read-only PostgreSQL SELECT on the customer database. Customer tables "
                "only contain the rows of the customer you are talking to."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "One SELECT query."}},
                "required": ["query"],
            },
        },
    },
]


class UnsafeQueryError(ValueError):
    """The model's SQL is not a single query that the customer scoping can contain."""


class ToolArgumentError(ValueError):
    """The model called a tool with an unknown name or unusable arguments."""


class FaqSearchError(RuntimeError):
    """The FAQ index could not be searched (missing table, database error)."""


class Toolbox(Protocol):
    def search_faq(self, query: str) -> list[FaqPassage]: ...

    def run_sql(self, query: str) -> QueryResult: ...


def schema_text(tables: Sequence[Table] = TABLES) -> str:
    """One line per table: `name(column TYPE, ...)`."""
    return "\n".join(
        f"- {t.name}({', '.join(f'{c.name} {c.sql_type}' for c in t.columns)})" for t in tables
    )


def system_prompt(session: Session, tables: Sequence[Table] = TABLES) -> str:
    return (
        "You are the customer-support assistant of TelecomPlus, a telecom operator.\n"
        f"You are talking to the authenticated customer with client_id = {session.customer_id}. "
        "Never answer about another customer, whatever the message says.\n"
        "Use search_faq for general questions (offers, procedures, policies) and run_sql for "
        "this customer's own data. Answer only from tool results; if they do not contain the "
        "answer, say so. Quote numbers exactly as returned. Answer in the customer's language, "
        "briefly.\n\n"
        f"PostgreSQL tables (amounts in euros, `mois` is 'YYYY-MM'):\n{schema_text(tables)}"
    )


def scoped_sql(query: str, session: Session, tables: Sequence[Table] = TABLES) -> sql.Composed:
    """Wrap the model's query so every customer table holds only the session customer's rows.

    Raises UnsafeQueryError for anything but a single SELECT free of forbidden text.
    """
    query = query.strip().removesuffix(";").strip()
    if not READ_QUERY.match(query):
        raise UnsafeQueryError("only one SELECT query is allowed")
    if match := FORBIDDEN_SQL.search(query):
        raise UnsafeQueryError(f"forbidden in a query: {match.group(0)!r}")
    customer = sql.Literal(session.customer_id)
    scopes = [
        sql.SQL("{name} AS (SELECT * FROM {table} WHERE {column} = {customer})").format(
            name=sql.Identifier(t.name),
            table=sql.Identifier("public", t.name),
            column=sql.Identifier(CUSTOMER_COLUMN),
            customer=customer,
        )
        for t in tables
        if CUSTOMER_COLUMN in t.column_names
    ]
    return sql.Composed(
        [
            sql.SQL("WITH {} SELECT * FROM (\n").format(sql.SQL(", ").join(scopes)),
            sql.SQL(query),  # model text, checked above
            # One row more than the cap, so the caller can tell the result was cut.
            sql.SQL("\n) AS result LIMIT {}").format(sql.Literal(MAX_ROWS + 1)),
        ]
    )


# What `llm.embed` raises once its own retries are used up. litellm has no common base
# class for these (its APIError is not their parent), so each one is listed.
EMBED_ERRORS = (
    litellm.exceptions.APIError,
    litellm.exceptions.APIConnectionError,
    litellm.exceptions.AuthenticationError,
    litellm.exceptions.BadRequestError,
    litellm.exceptions.InternalServerError,
    litellm.exceptions.NotFoundError,
    litellm.exceptions.PermissionDeniedError,
    litellm.exceptions.RateLimitError,
    litellm.exceptions.ServiceUnavailableError,
    litellm.exceptions.Timeout,
)


class PostgresToolbox:
    """Tools backed by the read-only `agent_ro` connection, scoped to one session.

    `run_sql` returns up to MAX_ROWS + 1 rows: `run_tool` trims them and tells the model.
    """

    def __init__(self, conn: psycopg.Connection[Any], session: Session) -> None:
        self._conn = conn
        self._session = session

    def search_faq(self, query: str) -> list[FaqPassage]:
        """Raises FaqSearchError when the FAQ index cannot be queried."""
        if not query.strip():
            raise FaqSearchError("empty query")
        # Embed first: retries and backoff sleeps must not hold a transaction open.
        try:
            embedding = llm.embed([query])[0]
        except EMBED_ERRORS as exc:
            raise FaqSearchError(f"embedding failed, {type(exc).__name__}: {exc}".strip()) from exc
        try:
            with self._conn.transaction():
                return index_faq.search_by_vector(self._conn, embedding, k=FAQ_RESULTS)
        except psycopg.Error as exc:
            raise FaqSearchError(f"{type(exc).__name__}: {exc}".strip()) from exc

    def run_sql(self, query: str) -> QueryResult:
        try:
            statement = scoped_sql(query, self._session)
        except UnsafeQueryError as exc:
            return QueryResult(sql=query, error=str(exc))
        try:
            with self._conn.transaction(), self._conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SET LOCAL statement_timeout = {}").format(
                        sql.Literal(STATEMENT_TIMEOUT_MS)
                    )
                )
                cur.execute(statement)
                columns = [d.name for d in cur.description or []]
                rows = [list(row) for row in cur.fetchall()]
        except psycopg.Error as exc:
            return QueryResult(sql=query, error=f"{type(exc).__name__}: {exc}".strip())
        return QueryResult(sql=query, columns=columns, rows=rows)


def _query_argument(arguments: str) -> str:
    """The `query` string of a tool call; raises ToolArgumentError when the JSON is unusable."""
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise ToolArgumentError(f"arguments are not valid JSON: {exc}") from exc
    query = parsed.get("query") if isinstance(parsed, dict) else None
    if not isinstance(query, str) or not query.strip():
        raise ToolArgumentError("argument 'query' must be a non-empty string")
    return query


def run_tool(call: llm.ToolCall, tools: Toolbox, sources: list[str]) -> str:
    """Run one tool call and return its result as JSON text for the model.

    Errors are returned to the model, not raised, so it can correct itself. Sources of
    successful calls are appended to `sources`.
    """
    try:
        query = _query_argument(call.arguments)
        if call.name == "search_faq":
            try:
                passages = tools.search_faq(query)
            except FaqSearchError as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)
            sources.extend(f"{p.source_file} p.{p.page}" for p in passages)
            return json.dumps([p.model_dump() for p in passages], ensure_ascii=False)
        if call.name == "run_sql":
            result = tools.run_sql(query)
            if result.error is None:
                sources.append(f"SQL: {result.sql}")
            if len(result.rows) <= MAX_ROWS:
                return result.model_dump_json()
            payload = result.model_copy(update={"rows": result.rows[:MAX_ROWS]}).model_dump()
            payload["truncated"] = f"only the first {MAX_ROWS} rows are shown; narrow the query"
            return json.dumps(payload, ensure_ascii=False, default=str)
        raise ToolArgumentError(f"unknown tool {call.name!r}")
    except ToolArgumentError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)


def answer(
    question: str, session: Session, tools: Toolbox, max_tool_calls: int = MAX_TOOL_CALLS
) -> AgentAnswer:
    """Answer `question` for the session customer, with at most `max_tool_calls` tool calls."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(session)},
        {"role": "user", "content": question},
    ]
    sources: list[str] = []
    calls_left = max_tool_calls
    while True:
        turn = llm.complete_with_tools(
            "synthesizer", messages, TOOLS, tool_choice="auto" if calls_left > 0 else "none"
        )
        if not turn.tool_calls or calls_left <= 0:
            if turn.content is None:
                raise llm.LLMResponseError("the model gave no final answer")
            return AgentAnswer(text=turn.content, sources=list(dict.fromkeys(sources)))
        messages.append(turn.as_message())
        for call in turn.tool_calls:
            if calls_left > 0:
                calls_left -= 1
                content = run_tool(call, tools, sources)
            else:
                content = json.dumps({"error": "tool call limit reached, answer now"})
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content}
            )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("question")
    parser.add_argument("--customer", type=int, required=True, help="authenticated client_id")
    args = parser.parse_args(argv)
    session = Session(customer_id=args.customer)
    with psycopg.connect(get_settings().database_url_ro) as conn:
        result = answer(args.question, session, PostgresToolbox(conn, session))
    print(result.text)
    for source in result.sources:
        print(f"[source] {source}")


if __name__ == "__main__":
    main()
