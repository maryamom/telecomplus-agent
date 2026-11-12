"""Audit trail of write actions, with the idempotency key that stops a retry running twice."""

import hashlib
import json
import uuid
from datetime import datetime
from typing import Any, Literal

import psycopg

AuditStatus = Literal["executed", "refused", "rate_limited"]

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS audit_log (
    id TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    tool TEXT NOT NULL,
    args JSONB NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('executed', 'refused', 'rate_limited')),
    approved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    idempotency_key TEXT NOT NULL
)
"""
# Only an executed action owns its key, so refused attempts can be retried later.
CREATE_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS audit_log_executed_key ON audit_log (idempotency_key) "
    "WHERE status = 'executed'"
)


def idempotency_key(thread_id: str, tool: str, args: dict[str, Any]) -> str:
    """Hash of thread, tool and arguments; equal calls give equal keys whatever the key order."""
    payload = json.dumps([thread_id, tool, args], sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def ensure_table(conn: psycopg.Connection[Any]) -> None:
    conn.execute(CREATE_TABLE)
    conn.execute(CREATE_INDEX)


def record(
    conn: psycopg.Connection[Any],
    *,
    customer_id: int,
    tool: str,
    args: dict[str, Any],
    status: AuditStatus,
    key: str,
    approved_at: datetime | None = None,
) -> str:
    """Insert one audit row and return its id."""
    audit_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO audit_log (id, customer_id, tool, args, status, approved_at, idempotency_key) "
        "VALUES (%s, %s, %s, %s::jsonb, %s, %s, %s)",
        (audit_id, customer_id, tool, json.dumps(args), status, approved_at, key),
    )
    return audit_id


def executed_id(conn: psycopg.Connection[Any], key: str) -> str | None:
    """Id of the audit row of an already executed action with this key, if any."""
    row = conn.execute(
        "SELECT id FROM audit_log WHERE idempotency_key = %s AND status = 'executed'", (key,)
    ).fetchone()
    return None if row is None else str(row[0])
