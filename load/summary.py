"""Pure helpers of the load test: questions, customer sessions, results/load_test.json.

Kept free of Locust imports (Locust monkey-patches the standard library through gevent), so the
unit tests can import it safely.
"""

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parent.parent
TESTSET = ROOT / "evals" / "testset_v1.jsonl"
DEFAULT_OUTPUT = ROOT / "results" / "load_test.json"

SIMULATED_USERS = 20
DURATION = "10m"
MAX_REQUESTS = 200
# Legitimate single-turn questions only: refusals and actions are not production traffic shapes,
# and an action would leave the thread waiting for a confirmation.
LOAD_TYPES = ("faq", "account", "both")


@dataclass(frozen=True)
class Caller:
    """One simulated user: the customer it acts for and its bearer token (None for a local API)."""

    customer_id: int
    token: str | None


def load_questions(path: Path = TESTSET, types: Sequence[str] = LOAD_TYPES) -> list[str]:
    """Last turn of every test-set item of the given types, in file order."""
    questions: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("type") in types and len(item.get("turns", [])) == 1:
            questions.append(item["turns"][-1])
    if not questions:
        raise ValueError(f"no question of types {types} in {path}")
    return questions


def load_customers(path: Path = TESTSET) -> list[int]:
    """Distinct customer ids of the test set, sorted."""
    ids = {
        int(item["customer_id"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and (item := json.loads(line)).get("customer_id")
    }
    return sorted(ids)


def parse_tokens(raw: str | None) -> dict[str, int]:
    """`LOAD_TOKENS` (same JSON as MCP_TOKENS: token -> customer id); empty when unset."""
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict) or not data:
        raise ValueError("LOAD_TOKENS must be a non-empty JSON object: token -> customer id")
    out: dict[str, int] = {}
    for token, cid in data.items():
        if not token or not isinstance(cid, int) or isinstance(cid, bool) or cid <= 0:
            raise ValueError("LOAD_TOKENS maps non-empty tokens to positive integer ids")
        out[str(token)] = cid
    return out


def callers(tokens: Mapping[str, int], customers: Sequence[int]) -> list[Caller]:
    """Pool of sessions: one per token (deployed API), else one per customer (local API)."""
    if tokens:
        return [Caller(cid, token) for token, cid in tokens.items()]
    if not customers:
        raise ValueError("no customer to simulate")
    return [Caller(cid, None) for cid in customers]


def assign(pool: Sequence[Caller], index: int) -> Caller:
    """Caller of the n-th simulated user: round robin, so users get different customers."""
    return pool[index % len(pool)]


def chat_body(caller: Caller, question: str, rng: random.Random) -> dict[str, Any]:
    """Body of POST /chat: a fresh thread per question, the graph agent."""
    return {
        "customer_id": caller.customer_id,
        "message": question,
        "thread_id": f"load-{rng.getrandbits(64):016x}",
        "agent": "graph",
    }


def headers(caller: Caller) -> dict[str, str]:
    return {"Authorization": f"Bearer {caller.token}"} if caller.token else {}


class TotalStats(Protocol):
    """The part of Locust's aggregated `stats.total` the report uses."""

    @property
    def num_requests(self) -> int: ...

    @property
    def num_failures(self) -> int: ...

    @property
    def total_rps(self) -> float: ...

    def get_response_time_percentile(self, percent: float) -> float: ...


def build_report(
    total: TotalStats,
    host: str,
    users: int,
    started: datetime,
    ended: datetime,
) -> dict[str, Any]:
    """`results/load_test.json`. Latencies are client-side, in milliseconds, over all requests."""
    if total.num_requests == 0:
        raise ValueError("the load test made no request")
    return {
        "date": ended.astimezone(UTC).date().isoformat(),
        "tool": "locust",
        "host": host,
        "simulated_users": users,
        "duration_s": round((ended - started).total_seconds(), 1),
        "requests": total.num_requests,
        "failures": total.num_failures,
        "error_rate": round(total.num_failures / total.num_requests, 4),
        "requests_per_s": round(total.total_rps, 3),
        "p50_ms": round(total.get_response_time_percentile(0.50)),
        "p95_ms": round(total.get_response_time_percentile(0.95)),
        "endpoint": "POST /chat (agent=graph)",
        "questions": "single-turn faq, account and both items of evals/testset_v1.jsonl",
    }


def write_report(report: Mapping[str, Any], path: Path = DEFAULT_OUTPUT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
