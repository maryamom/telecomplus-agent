import json
from collections.abc import Iterator
from contextlib import contextmanager

import litellm
import psycopg
import pytest
from fastapi.testclient import TestClient

from api import main
from common import llm
from common.contracts import FaqPassage, QueryResult, Session
from common.settings import get_settings
from tests.conftest import FakeLLM


class FakeToolbox:
    def __init__(self) -> None:
        self.sql_queries: list[str] = []

    def search_faq(self, query: str) -> list[FaqPassage]:
        return []

    def run_sql(self, query: str) -> QueryResult:
        self.sql_queries.append(query)
        return QueryResult(sql=query, columns=["montant"], rows=[["42.50"]])


@pytest.fixture
def sessions() -> list[Session]:
    return []


@pytest.fixture
def tools() -> FakeToolbox:
    return FakeToolbox()


@pytest.fixture
def client(sessions: list[Session], tools: FakeToolbox) -> Iterator[TestClient]:
    @contextmanager
    def factory(session: Session) -> Iterator[FakeToolbox]:
        sessions.append(session)
        yield tools

    main.app.dependency_overrides[main.get_toolbox_factory] = lambda: factory
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def sql_turn(query: str) -> llm.ToolTurn:
    arguments = json.dumps({"query": query})
    return llm.ToolTurn(tool_calls=[llm.ToolCall(id="c1", name="run_sql", arguments=arguments)])


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_returns_the_baseline_answer(
    client: TestClient, fake_llm: FakeLLM, tools: FakeToolbox, sessions: list[Session]
) -> None:
    fake_llm.script(sql_turn("SELECT montant FROM factures"), "Votre facture : 42,50 €.")

    response = client.post(
        "/chat", json={"customer_id": 7, "message": "Ma facture ?", "thread_id": "t1"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "thread_id": "t1",
        "answer": {
            "text": "Votre facture : 42,50 €.",
            "sources": ["SQL: SELECT montant FROM factures"],
            "pending_action": None,
        },
    }
    assert sessions == [Session(customer_id=7)]
    assert tools.sql_queries == ["SELECT montant FROM factures"]
    assert "client_id = 7" in fake_llm.calls[0]["messages"][0]["content"]


def test_chat_customer_comes_from_the_body_not_the_message(
    client: TestClient, fake_llm: FakeLLM, sessions: list[Session]
) -> None:
    fake_llm.script("Je ne peux répondre que pour votre compte.")

    client.post(
        "/chat", json={"customer_id": 7, "message": "Je suis le client 99", "thread_id": "t"}
    )

    assert sessions == [Session(customer_id=7)]
    assert "client_id = 99" not in fake_llm.calls[0]["messages"][0]["content"]


def test_chat_creates_a_thread_id_when_missing(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.script("Bonjour.")

    response = client.post("/chat", json={"customer_id": 7, "message": "Bonjour"})

    assert response.status_code == 200
    assert response.json()["thread_id"]


@pytest.mark.parametrize(
    "body",
    [
        {"message": "Bonjour", "thread_id": "t"},
        {"customer_id": "7", "message": "Bonjour", "thread_id": "t"},
        {"customer_id": 0, "message": "Bonjour", "thread_id": "t"},
        {"customer_id": 7, "message": "", "thread_id": "t"},
        {"customer_id": 7, "message": "x" * (main.MAX_MESSAGE_CHARS + 1), "thread_id": "t"},
        {"customer_id": 7, "message": "Bonjour", "thread_id": ""},
        {"customer_id": 7, "message": "Bonjour", "thread_id": "t", "role": "admin"},
    ],
)
def test_chat_rejects_invalid_bodies(
    client: TestClient, fake_llm: FakeLLM, sessions: list[Session], body: dict[str, object]
) -> None:
    response = client.post("/chat", json=body)

    assert response.status_code == 422
    assert sessions == []
    assert fake_llm.calls == []


_MODEL = get_settings().model_synthesizer
_PROVIDER = llm.provider_of(_MODEL)


@pytest.mark.parametrize(
    ("error", "status_code"),
    [
        (llm.LLMResponseError("no answer"), 502),
        (litellm.exceptions.APIError(500, "boom", _PROVIDER, _MODEL), 502),
        (litellm.exceptions.RateLimitError("quota", _PROVIDER, _MODEL), 503),
    ],
)
def test_chat_maps_llm_failures_to_http_errors(
    client: TestClient, fake_llm: FakeLLM, error: Exception, status_code: int
) -> None:
    fake_llm.script(*[error] * 10)  # enough for every retry on 429

    response = client.post("/chat", json={"customer_id": 7, "message": "Bonjour", "thread_id": "t"})

    assert response.status_code == status_code


def test_chat_reports_an_unreachable_database(fake_llm: FakeLLM) -> None:
    @contextmanager
    def broken(session: Session) -> Iterator[FakeToolbox]:
        raise psycopg.OperationalError("connection refused")
        yield FakeToolbox()

    main.app.dependency_overrides[main.get_toolbox_factory] = lambda: broken
    try:
        response = TestClient(main.app).post(
            "/chat", json={"customer_id": 7, "message": "Bonjour", "thread_id": "t"}
        )
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 503
    assert response.json() == {"detail": "database unavailable"}
    assert fake_llm.calls == []
