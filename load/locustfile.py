"""Load test of POST /chat: `make load-test HOST=<url>` (default: the local API on :8000).

20 simulated users (Locust), 10 minutes, at most 200 requests in total (the budget of the plan:
each request makes several paid LLM calls). Questions are the single-turn faq / account / both items
of `evals/testset_v1.jsonl`; each simulated user acts for a different customer session. Against a
deployed API, set LOAD_TOKENS to the same JSON as MCP_TOKENS (token -> customer id).
When Locust stops, the totals are written to `results/load_test.json`.
"""

import os
import random
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task
from locust.env import Environment

from load import summary

QUESTIONS = summary.load_questions()
POOL = summary.callers(
    summary.parse_tokens(os.environ.get("LOAD_TOKENS")), summary.load_customers()
)
_user_index = count()
_sent = count(1)
_started: dict[str, datetime] = {}


class ChatUser(HttpUser):
    """One simulated customer: asks a question, reads the answer, waits, asks again."""

    # About one question a minute per user (an answer takes 5-20 s): 20 users stay near the budget.
    wait_time = between(35, 55)

    def on_start(self) -> None:
        self.caller = summary.assign(POOL, next(_user_index))
        self.rng = random.Random()

    @task
    def ask(self) -> None:
        if next(_sent) > summary.MAX_REQUESTS:
            if self.environment.runner is not None:
                self.environment.runner.quit()
            return
        body = summary.chat_body(self.caller, self.rng.choice(QUESTIONS), self.rng)
        with self.client.post(
            "/chat",
            json=body,
            headers=summary.headers(self.caller),
            name="POST /chat",
            timeout=120,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            elif not response.json().get("answer", {}).get("text"):
                response.failure("empty answer")


def _on_start(environment: Environment, **kwargs: Any) -> None:
    _started["at"] = datetime.now(UTC)


def _on_quit(environment: Environment, **kwargs: Any) -> None:
    started = _started.get("at", datetime.now(UTC))
    runner = environment.runner
    users = runner.target_user_count if runner is not None else summary.SIMULATED_USERS
    try:
        report = summary.build_report(
            environment.stats.total,
            environment.host or "",
            users or summary.SIMULATED_USERS,
            started,
            datetime.now(UTC),
        )
    except ValueError as exc:
        print(f"load test report not written: {exc}")
        return
    output = Path(os.environ.get("LOAD_OUTPUT") or summary.DEFAULT_OUTPUT)
    print(f"wrote {summary.write_report(report, output)}")


# Locust's EventHook.add_listener has no type hints (third-party); the ignores cover only that.
events.test_start.add_listener(_on_start)  # type: ignore[no-untyped-call]
events.quitting.add_listener(_on_quit)  # type: ignore[no-untyped-call]
