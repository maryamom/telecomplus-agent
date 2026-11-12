import json
import os
import uuid
from collections.abc import Iterator

import psycopg
import pytest
from redis import Redis

from common.contracts import Session
from common.settings import get_settings
from mcp_server import actions, audit

# The autouse settings fixture hides DATABASE_URL and REDIS_URL; the TEST_ variables let a
# worktree whose containers use other host ports point elsewhere.
DB_URL = os.environ.get("TEST_DATABASE_URL", get_settings().database_url)
REDIS_URL = os.environ.get("TEST_REDIS_URL", get_settings().redis_url)


def test_idempotency_key_ignores_argument_order() -> None:
    a = audit.idempotency_key("t1", "create_ticket", {"category": "billing", "description": "x"})
    b = audit.idempotency_key("t1", "create_ticket", {"description": "x", "category": "billing"})
    assert a == b


def test_idempotency_key_differs_by_thread_tool_and_args() -> None:
    base = audit.idempotency_key("t1", "create_ticket", {"a": 1})
    assert base != audit.idempotency_key("t2", "create_ticket", {"a": 1})
    assert base != audit.idempotency_key("t1", "schedule_callback", {"a": 1})
    assert base != audit.idempotency_key("t1", "create_ticket", {"a": 2})


@pytest.fixture
def redis_client() -> Iterator[Redis]:
    client = Redis.from_url(REDIS_URL)
    yield client
    client.close()


@pytest.fixture
def thread_id(redis_client: Redis) -> Iterator[str]:
    thread = f"test-{uuid.uuid4()}"
    yield thread
    redis_client.delete(f"rate:write:{thread}")
    with psycopg.connect(DB_URL) as conn:
        conn.execute("DELETE FROM audit_log WHERE args->>'thread' = %s", (thread,))
        conn.execute("DELETE FROM action_requests WHERE args->>'thread' = %s", (thread,))


def _add_request(thread: str, status: str = "confirmed", customer_id: int = 1) -> str:
    request_id = str(uuid.uuid4())
    # The request id inside the arguments makes each request's idempotency key unique.
    args = json.dumps({"thread": thread, "n": request_id})
    with psycopg.connect(DB_URL) as conn:
        conn.execute(actions.CREATE_TABLE)
        conn.execute(actions.ADD_APPROVED_AT)
        conn.execute(
            "INSERT INTO action_requests (id, customer_id, tool, args, status, approved_at) "
            "VALUES (%s, %s, 'create_ticket', %s::jsonb, %s, now())",
            (request_id, customer_id, args, status),
        )
    return request_id


def _run(redis: Redis, request_id: str, thread: str, customer_id: int = 1) -> str:
    return actions.execute_action(
        DB_URL, redis, request_id, Session(customer_id=customer_id), thread
    )


def _audit_statuses(request_id: str) -> list[str]:
    with psycopg.connect(DB_URL) as conn:
        rows = conn.execute(
            "SELECT a.status FROM audit_log a JOIN action_requests r ON a.args = r.args "
            "WHERE r.id = %s ORDER BY a.created_at",
            (request_id,),
        ).fetchall()
    return [r[0] for r in rows]


@pytest.mark.db
def test_confirmed_request_runs_and_is_audited(redis_client: Redis, thread_id: str) -> None:
    request_id = _add_request(thread_id)
    assert _run(redis_client, request_id, thread_id)
    assert _audit_statuses(request_id) == ["executed"]


@pytest.mark.db
@pytest.mark.parametrize("status", ["pending", "rejected"])
def test_unapproved_request_never_runs(redis_client: Redis, thread_id: str, status: str) -> None:
    request_id = _add_request(thread_id, status=status)
    with pytest.raises(actions.ActionRefused):
        _run(redis_client, request_id, thread_id)
    assert _audit_statuses(request_id) == ["refused"]


@pytest.mark.db
def test_other_customers_request_is_unknown(redis_client: Redis, thread_id: str) -> None:
    request_id = _add_request(thread_id, customer_id=2)
    with pytest.raises(actions.ActionRefused, match="unknown"):
        _run(redis_client, request_id, thread_id, customer_id=1)
    assert _audit_statuses(request_id) == []


@pytest.mark.db
def test_retry_returns_first_result_and_costs_no_quota(redis_client: Redis, thread_id: str) -> None:
    request_id = _add_request(thread_id)
    first = _run(redis_client, request_id, thread_id)
    assert _run(redis_client, request_id, thread_id) == first
    assert _audit_statuses(request_id) == ["executed"]
    assert int(redis_client.get(f"rate:write:{thread_id}")) == 1  # type: ignore[arg-type]


@pytest.mark.db
def test_fourth_action_in_an_hour_is_rate_limited(redis_client: Redis, thread_id: str) -> None:
    for _ in range(actions.MAX_WRITES_PER_HOUR):
        _run(redis_client, _add_request(thread_id), thread_id)
    fourth = _add_request(thread_id)
    with pytest.raises(actions.RateLimited):
        _run(redis_client, fourth, thread_id)
    assert _audit_statuses(fourth) == ["rate_limited"]
    assert 0 < redis_client.ttl(f"rate:write:{thread_id}") <= actions.RATE_WINDOW_SECONDS


@pytest.mark.db
def test_rate_limit_is_per_session(redis_client: Redis, thread_id: str) -> None:
    other = f"{thread_id}-other"
    try:
        for _ in range(actions.MAX_WRITES_PER_HOUR):
            _run(redis_client, _add_request(thread_id), thread_id)
        assert _run(redis_client, _add_request(other), other)
    finally:
        redis_client.delete(f"rate:write:{other}")
        with psycopg.connect(DB_URL) as conn:
            conn.execute("DELETE FROM audit_log WHERE args->>'thread' = %s", (other,))
            conn.execute("DELETE FROM action_requests WHERE args->>'thread' = %s", (other,))
