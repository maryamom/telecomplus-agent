"""Write requests: a tool call only inserts a `pending` row, nothing is executed.

Phase 3 turns a pending row into an action once the customer has confirmed it.
"""

import json
import uuid
from datetime import datetime
from typing import Any, Literal

import psycopg
from pydantic import Field, TypeAdapter

from common.contracts import ActionRequest, Contract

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

MAX_DESCRIPTION_CHARS = 2000
_SLOT = TypeAdapter(datetime)


class InvalidRequest(ValueError):
    """A write tool received arguments it cannot turn into a request."""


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
