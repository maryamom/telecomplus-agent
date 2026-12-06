"""HTTP API in front of the supervisor graph.

Usage: `uv run uvicorn api.main:app --reload`

`GET /health` says the process is up. `POST /chat` runs one message through the graph. When the
graph proposes a write action it pauses (LangGraph `interrupt`) and `/chat` returns the action in
`answer.pending_action`. `POST /confirm` resumes the thread with `confirm` or `reject`; only
`confirm` runs the action. Threads are saved by a Postgres checkpointer, so they survive a restart.

Authentication: with `API_REQUIRE_TOKEN=true` (mandatory for any deployment reachable from the
network) every /chat and /confirm call needs `Authorization: Bearer <token>`, looked up in the
same `MCP_TOKENS` table as the Data MCP server; the token's customer must equal the body's
`customer_id` (401 without a valid token, 403 for another customer). With the flag off (local
runs, the evaluation) the body's `customer_id` stands in for the authenticated session. Either
way it becomes a `Session` here, before the agent sees anything; the message text is never used
to pick the customer. A thread belongs to the customer that started it: any other customer gets
a 404 for it.
"""

import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from typing import Annotated, Any, Literal

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from litellm.exceptions import APIError, RateLimitError
from pydantic import BaseModel, ConfigDict, Field

from agent import baseline
from agent.approval import CONFIRM, REJECT
from agent.graph import build_graph, paused_or_final
from agent.mcp_client import DataMCPClient, token_for_customer
from agent.state import initial_state
from common import llm
from common.contracts import AgentAnswer, Session
from common.settings import get_settings
from mcp_server import auth

MAX_MESSAGE_CHARS = 2000

# Compiled graph for one session. Tests override `get_graph_factory` with an in-memory one.
GraphFactory = Callable[[Session], Any]
ToolboxFactory = Callable[[Session], AbstractContextManager[baseline.Toolbox]]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: int = Field(gt=0, strict=True)
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1, max_length=100)
    # "graph" runs the supervisor graph with human approval; the baseline keeps no memory.
    agent: Literal["baseline", "graph"] = "baseline"


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: int = Field(gt=0, strict=True)
    thread_id: str = Field(min_length=1, max_length=100)
    decision: Literal["confirm", "reject"]


class ChatResponse(BaseModel):
    thread_id: str
    answer: AgentAnswer


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open the Postgres checkpointer once; it creates its tables on first start."""
    async with AsyncPostgresSaver.from_conn_string(get_settings().database_url) as saver:
        await saver.setup()
        app.state.checkpointer = saver
        yield


@contextmanager
def postgres_toolbox(session: Session) -> Iterator[baseline.Toolbox]:
    """Baseline tools on a fresh read-only `agent_ro` connection, closed after the request."""
    with psycopg.connect(get_settings().database_url_ro) as conn:
        yield baseline.PostgresToolbox(conn, session)


def get_toolbox_factory() -> ToolboxFactory:
    """FastAPI dependency; tests override it to run without Postgres."""
    return postgres_toolbox


def get_graph_factory() -> GraphFactory:
    """FastAPI dependency: compiled graph with the session's MCP client and the shared saver."""

    def factory(session: Session) -> Any:
        client = DataMCPClient.for_token(token_for_customer(session.customer_id))
        return build_graph(client, checkpointer=app.state.checkpointer)

    return factory


def get_token_table() -> dict[str, int] | None:
    """FastAPI dependency: the bearer-token table when tokens are required, else None."""
    if not get_settings().api_require_token:
        return None
    return auth.parse_tokens(auth.get_auth_settings().mcp_tokens.get_secret_value())


def check_caller(
    customer_id: int, authorization: str | None, tokens: dict[str, int] | None
) -> None:
    """Reject a call whose bearer token is missing, unknown, or owned by another customer."""
    if tokens is None:
        return
    session = auth.session_for_token(authorization, tokens)
    if session is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "missing or invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if session.customer_id != customer_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "token does not match the customer")


app = FastAPI(title="TelecomPlus Agent API", version="0.3.0", lifespan=lifespan)

Factory = Annotated[GraphFactory, Depends(get_graph_factory)]
Toolboxes = Annotated[ToolboxFactory, Depends(get_toolbox_factory)]
Tokens = Annotated[dict[str, int] | None, Depends(get_token_table)]
AuthHeader = Annotated[str | None, Header()]


def _config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


async def _owned_state(graph: Any, thread_id: str, session: Session) -> Any:
    """Saved state of a thread, or 404 when it belongs to another customer."""
    snapshot = await graph.aget_state(_config(thread_id))
    owner = snapshot.values.get("session") if snapshot.values else None
    if owner is not None and owner.customer_id != session.customer_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "unknown thread")
    return snapshot


async def _run(graph: Any, thread_id: str, payload: Any) -> ChatResponse:
    try:
        await graph.ainvoke(payload, _config(thread_id))
        snapshot = await graph.aget_state(_config(thread_id))
        return ChatResponse(thread_id=thread_id, answer=paused_or_final(snapshot))
    except psycopg.OperationalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable") from exc
    except RateLimitError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "LLM rate limit") from exc
    except (llm.LLMResponseError, APIError) as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "LLM provider error") from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _baseline_chat(
    request: ChatRequest, session: Session, toolboxes: ToolboxFactory
) -> ChatResponse:
    try:
        with toolboxes(session) as tools:
            answer = baseline.answer(request.message, session, tools)
    except psycopg.OperationalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database unavailable") from exc
    except RateLimitError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "LLM rate limit") from exc
    except (llm.LLMResponseError, APIError) as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "LLM provider error") from exc
    return ChatResponse(thread_id=request.thread_id, answer=answer)


@app.post("/chat")
async def chat(
    request: ChatRequest,
    factory: Factory,
    toolboxes: Toolboxes,
    tokens: Tokens,
    authorization: AuthHeader = None,
) -> ChatResponse:
    """Run one message. A graph thread that waits for a confirmation accepts no new message."""
    check_caller(request.customer_id, authorization, tokens)
    session = Session(customer_id=request.customer_id)
    if request.agent == "baseline":
        return await run_in_threadpool(_baseline_chat, request, session, toolboxes)
    graph = factory(session)
    snapshot = await _owned_state(graph, request.thread_id, session)
    if snapshot.next:
        raise HTTPException(status.HTTP_409_CONFLICT, "an action awaits confirmation")
    return await _run(graph, request.thread_id, initial_state(session, request.message))


@app.post("/confirm")
async def confirm(
    request: ConfirmRequest, factory: Factory, tokens: Tokens, authorization: AuthHeader = None
) -> ChatResponse:
    """Resume a paused thread. Confirming twice is a 409, so an action runs at most once."""
    check_caller(request.customer_id, authorization, tokens)
    session = Session(customer_id=request.customer_id)
    graph = factory(session)
    snapshot = await _owned_state(graph, request.thread_id, session)
    if not snapshot.next or snapshot.values.get("pending_action") is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "no action awaits confirmation")
    decision = CONFIRM if request.decision == CONFIRM else REJECT
    return await _run(graph, request.thread_id, Command(resume=decision))
