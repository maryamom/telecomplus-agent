"""Write requests: a tool call only inserts a `pending` row, nothing is executed.

Phase 3 turns a pending row into an action once the customer has confirmed it.
"""

import json
import uuid
from datetime import datetime
from typing import Any, Literal

import psycopg
from pydantic import Field, TypeAdapter
from redis import Redis

from common.contracts import ActionRequest, Contract, Session
from mcp_server import audit

TicketCategory = Literal["billing", "technical", "contract", "other"]

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS action_requests (
    id TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    tool TEXT NOT NULL,
    args JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'confirmed', 'rejected')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
)
"""
ADD_APPROVED_AT = "ALTER TABLE action_requests ADD COLUMN IF NOT EXISTS approved_at TIMESTAMPTZ"

MAX_DESCRIPTION_CHARS = 2000
MAX_WRITES_PER_HOUR = 3
RATE_WINDOW_SECONDS = 3600
_SLOT = TypeAdapter(datetime)


class InvalidRequest(ValueError):
    """A write tool received arguments it cannot turn into a request."""


class ActionRefused(Exception):
    """An action was not executed: unknown, not approved, or not owned by the session."""


class RateLimited(ActionRefused):
    """The session used up its write actions for the hour."""


class TicketArgs(Contract):
    category: TicketCategory
    description: str = Field(min_length=1, max_length=MAX_DESCRIPTION_CHARS)


class PlanChangeArgs(Contract):
    plan_id: int = Field(gt=0, strict=True)


class CallbackArgs(Contract):
    slot: datetime


def parse_slot(slot: str) -> datetime:
    """An ISO 8601 date and time with a UTC offset, such as 2026-03-02T14:00:00+01:00."""
    try:
        parsed = _SLOT.validate_python(slot, strict=False)
    except ValueError as exc:
        raise InvalidRequest(f"slot must be an ISO 8601 date and time: {exc}") from exc
    if parsed.tzinfo is None:
        raise InvalidRequest("slot must include a UTC offset, e.g. 2026-03-02T14:00:00+01:00")
    return parsed


def insert_pending(db_url: str, customer_id: int, tool: str, args: dict[str, Any]) -> ActionRequest:
    """Insert one `pending` row for `customer_id` and return it."""
    request = ActionRequest(id=str(uuid.uuid4()), tool=tool, args=args)
    with psycopg.connect(db_url) as conn:
        conn.execute(CREATE_TABLE)
        conn.execute(
            "INSERT INTO action_requests (id, customer_id, tool, args, status) "
            "VALUES (%s, %s, %s, %s::jsonb, 'pending')",
            (request.id, customer_id, tool, json.dumps(args)),
        )
    return request


def _take_write_slot(redis: Redis, thread_id: str) -> bool:
    """Count one write action for this session; False once the hourly limit is used up."""
    key = f"rate:write:{thread_id}"
    count = int(redis.incr(key))
    if count == 1:
        redis.expire(key, RATE_WINDOW_SECONDS)
    return count <= MAX_WRITES_PER_HOUR


def execute_action(
    db_url: str, redis: Redis, request_id: str, session: Session, thread_id: str
) -> str:
    """Run an approved request of this customer, once. Returns the id of its audit row.

    Only a `confirmed` request owned by the session's customer runs. A retry of an action that
    already ran returns the first audit id and neither runs nor counts against the rate limit.
    Every refusal is written to `audit_log` before the exception is raised.
    """
    refusal: ActionRefused | None = None
    audit_id = ""
    with psycopg.connect(db_url) as conn:
        conn.execute(CREATE_TABLE)
        conn.execute(ADD_APPROVED_AT)
        audit.ensure_table(conn)
        row = conn.execute(
            "SELECT tool, args, status, approved_at FROM action_requests "
            "WHERE id = %s AND customer_id = %s",
            (request_id, session.customer_id),
        ).fetchone()
        if row is None:
            # Same answer for an unknown id and another customer's id: no existence leak.
            raise ActionRefused("unknown request")
        tool, args, status, approved_at = row
        key = audit.idempotency_key(thread_id, tool, args)
        fields = {"customer_id": session.customer_id, "tool": tool, "args": args, "key": key}
        if status != "confirmed":
            audit.record(conn, status="refused", **fields)
            refusal = ActionRefused(f"request is {status}, only a confirmed request can run")
        elif (previous := audit.executed_id(conn, key)) is not None:
            audit_id = previous
        elif not _take_write_slot(redis, thread_id):
            audit.record(conn, status="rate_limited", approved_at=approved_at, **fields)
            refusal = RateLimited(f"limit of {MAX_WRITES_PER_HOUR} write actions per hour reached")
        else:
            audit_id = audit.record(conn, status="executed", approved_at=approved_at, **fields)
    # Raised after the block so the audit row is committed, not rolled back.
    if refusal is not None:
        raise refusal
    return audit_id
