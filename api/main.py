"""HTTP API in front of the agent.

Usage: `uv run uvicorn api.main:app --reload`

`GET /health` says the process is up. `POST /chat` answers one message with the baseline agent.

There is no authentication yet, so /chat is for LOCAL USE ONLY and must not be exposed until an
authentication layer derives `customer_id` from the session. Meanwhile the body's `customer_id`
stands in for the authenticated session and is turned into a `Session` here, before the agent
sees anything. The message text is never used to pick the customer. `thread_id` is echoed back;
the baseline keeps no memory between turns.
"""

import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, status
from litellm.exceptions import APIError, RateLimitError
from pydantic import BaseModel, ConfigDict, Field

from agent import baseline
from common import llm
from common.contracts import AgentAnswer, Session
from common.settings import get_settings

MAX_MESSAGE_CHARS = 2000

ToolboxFactory = Callable[[Session], AbstractContextManager[baseline.Toolbox]]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: int = Field(gt=0, strict=True)
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1, max_length=100)


class ChatResponse(BaseModel):
    thread_id: str
    answer: AgentAnswer


@contextmanager
def postgres_toolbox(session: Session) -> Iterator[baseline.Toolbox]:
    """Baseline tools on a fresh read-only `agent_ro` connection, closed after the request."""
    with psycopg.connect(get_settings().database_url_ro) as conn:
        yield baseline.PostgresToolbox(conn, session)


def get_toolbox_factory() -> ToolboxFactory:
    """FastAPI dependency; tests override it to run without Postgres."""
    return postgres_toolbox


app = FastAPI(title="TelecomPlus Agent API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
def chat(
    request: ChatRequest, toolbox_factory: Annotated[ToolboxFactory, Depends(get_toolbox_factory)]
) -> ChatResponse:
    """Answer one message for the customer of the session. Sync: FastAPI runs it in a thread."""
    session = Session(customer_id=request.customer_id)
    try:
        with toolbox_factory(session) as tools:
            answer = baseline.answer(request.message, session, tools)
    except psycopg.OperationalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable") from exc
    except RateLimitError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "LLM rate limit") from exc
    except (llm.LLMResponseError, APIError) as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "LLM provider error") from exc
    return ChatResponse(thread_id=request.thread_id, answer=answer)
