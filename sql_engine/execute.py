"""Run validated, isolated SQL on the read-only connection with a statement timeout."""

from decimal import Decimal
from typing import Any

import psycopg

STATEMENT_TIMEOUT_MS = 5000


class ExecutionError(RuntimeError):
    """The database refused or failed the query. The message can be sent back to the model."""


def json_native(value: Any) -> Any:
    """A cell value in the form JSON carries it: numbers stay numbers, dates become ISO text.

    Postgres hands back `Decimal` for NUMERIC and `date`/`datetime` for dates. Serialised as
    JSON (the MCP transport), a `Decimal` would become text, so a correct `34.99` would reach the
    client as `"34.99"`. Converting here keeps a number a number end to end.
    """
    if isinstance(value, Decimal):
        return float(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def execute_sql(sql: str, db_url: str) -> tuple[list[str], list[list[Any]]]:
    """Return (column names, rows). The session is read-only whatever the role can do."""
    options = f"-c statement_timeout={STATEMENT_TIMEOUT_MS}"
    try:
        with psycopg.connect(db_url, options=options) as conn:
            conn.read_only = True
            with conn.cursor() as cur:
                cur.execute(sql)
                columns = [d.name for d in cur.description or []]
                rows = [list(row) for row in cur.fetchall()]
    except psycopg.Error as exc:
        raise ExecutionError(str(exc).strip()) from exc
    return columns, rows
