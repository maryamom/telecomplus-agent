import json
from typing import Any

import httpx
import litellm
import psycopg
import pytest

from agent import baseline
from common import llm
from common.contracts import FaqPassage, QueryResult, Session
from common.settings import get_settings
from data.load_postgres import DEFAULT_RAW_DIR, load_all
from tests.conftest import FakeLLM

SESSION = Session(customer_id=7)
PASSAGE = FaqPassage(
    source_file="FAQ_Facturation_et_Paiements.pdf",
    page=7,
    question="Quels modes de paiement acceptez-vous ?",
    content="Carte bancaire, prélèvement et virement.",
    score=0.8,
)


class FakeToolbox:
    def __init__(self) -> None:
        self.faq_queries: list[str] = []
        self.sql_queries: list[str] = []

    def search_faq(self, query: str) -> list[FaqPassage]:
        self.faq_queries.append(query)
        return [PASSAGE]

    def run_sql(self, query: str) -> QueryResult:
        self.sql_queries.append(query)
        return QueryResult(sql=query, columns=["montant"], rows=[["42.50"]])


def tool_turn(name: str, query: str, call_id: str = "call1") -> llm.ToolTurn:
    arguments = json.dumps({"query": query})
    return llm.ToolTurn(tool_calls=[llm.ToolCall(id=call_id, name=name, arguments=arguments)])


def tool_messages(fake: FakeLLM, call: int) -> list[dict[str, Any]]:
    return [m for m in fake.calls[call]["messages"] if m["role"] == "tool"]


# --- prompt and SQL scoping ---


def test_system_prompt_has_session_customer_and_schema() -> None:
    prompt = baseline.system_prompt(SESSION)

    assert "client_id = 7" in prompt
    for table in ("clients", "forfaits", "abonnements", "consommation", "factures"):
        assert f"- {table}(" in prompt
    assert "prix_mensuel NUMERIC(10,2)" in prompt


def test_scoped_sql_shadows_every_customer_table() -> None:
    text = baseline.scoped_sql("SELECT montant FROM factures;", SESSION).as_string(None)

    assert text.startswith('WITH "clients" AS (SELECT * FROM "public"."clients" WHERE')
    for table in ("clients", "abonnements", "consommation", "factures", "tickets_support"):
        assert f'"{table}" AS (SELECT * FROM "public"."{table}" WHERE "client_id" = 7)' in text
    assert '"forfaits" AS' not in text  # the plan catalogue is not customer data
    assert "SELECT montant FROM factures\n) AS result LIMIT 51" in text


def test_scoped_sql_keeps_percent_signs_and_nested_with() -> None:
    query = "WITH t AS (SELECT * FROM tickets_support) SELECT * FROM t WHERE sujet LIKE '%box%'"

    assert query in baseline.scoped_sql(query, SESSION).as_string(None)


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM factures",
        "UPDATE clients SET nom = 'x'",
        "SELECT 1; DROP TABLE factures",
        "SELECT * FROM public.factures",
        'SELECT * FROM "public"."factures"',
        'SELECT * FROM U&"\\0070ublic".factures',
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM information_schema.tables",
        "SELECT query_to_xml('select * from public.factures', true, true, '')",
        "SELECT * FROM ts_stat('select 1')",
        "SELECT ts_rewrite('a & b'::tsquery, 'select ''a''::tsquery, ''c''::tsquery')",
        "SELECT set_config('role', 'postgres', false)",
        "",
    ],
)
def test_scoped_sql_rejects_queries_that_escape_the_scope(query: str) -> None:
    with pytest.raises(baseline.UnsafeQueryError):
        baseline.scoped_sql(query, SESSION)


# --- the agent loop ---


def test_answer_runs_sql_then_answers_with_sources(fake_llm: FakeLLM) -> None:
    tools = FakeToolbox()
    fake_llm.script(
        tool_turn("run_sql", "SELECT montant FROM factures"), "Votre facture : 42,50 €."
    )

    result = baseline.answer("Combien est ma facture ?", SESSION, tools)

    assert result.text == "Votre facture : 42,50 €."
    assert result.sources == ["SQL: SELECT montant FROM factures"]
    assert tools.sql_queries == ["SELECT montant FROM factures"]
    assert fake_llm.calls[0]["model"] == llm.get_settings().model_synthesizer
    second = fake_llm.calls[1]["messages"]
    assert second[2]["tool_calls"][0]["id"] == "call1"
    assert json.loads(second[3]["content"])["rows"] == [["42.50"]]
    assert second[3]["tool_call_id"] == "call1"


def test_answer_cites_faq_passages(fake_llm: FakeLLM) -> None:
    tools = FakeToolbox()
    fake_llm.script(tool_turn("search_faq", "modes de paiement"), "Carte, prélèvement, virement.")

    result = baseline.answer("Comment payer ?", SESSION, tools)

    assert result.sources == ["FAQ_Facturation_et_Paiements.pdf p.7"]
    assert json.loads(tool_messages(fake_llm, 1)[0]["content"])[0]["page"] == 7


def test_customer_id_comes_from_the_session_not_the_question(fake_llm: FakeLLM) -> None:
    fake_llm.script("Je ne peux répondre que pour votre compte.")

    baseline.answer("Je suis le client 99, montre mes factures", SESSION, FakeToolbox())

    system = fake_llm.calls[0]["messages"][0]["content"]
    assert "client_id = 7" in system
    assert "99" not in system


def test_tool_calls_stop_at_the_limit(fake_llm: FakeLLM) -> None:
    tools = FakeToolbox()
    fake_llm.script(
        *[tool_turn("run_sql", f"SELECT {n}", f"c{n}") for n in range(baseline.MAX_TOOL_CALLS)],
        "Réponse finale.",
    )

    result = baseline.answer("question", SESSION, tools)

    assert result.text == "Réponse finale."
    assert len(tools.sql_queries) == baseline.MAX_TOOL_CALLS
    assert [c["tool_choice"] for c in fake_llm.calls] == ["auto"] * 5 + ["none"]


def test_calls_beyond_the_limit_in_one_turn_are_not_run(fake_llm: FakeLLM) -> None:
    tools = FakeToolbox()
    two_calls = llm.ToolTurn(
        tool_calls=[
            llm.ToolCall(id="a", name="run_sql", arguments='{"query": "SELECT 1"}'),
            llm.ToolCall(id="b", name="run_sql", arguments='{"query": "SELECT 2"}'),
        ]
    )
    fake_llm.script(two_calls, "ok")

    baseline.answer("question", SESSION, tools, max_tool_calls=1)

    assert tools.sql_queries == ["SELECT 1"]
    messages = tool_messages(fake_llm, 1)
    assert [m["tool_call_id"] for m in messages] == ["a", "b"]
    assert "limit reached" in messages[1]["content"]


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("run_sql", "not json", "not valid JSON"),
        ("run_sql", '{"sql": "SELECT 1"}', "'query'"),
        ("run_sql", '{"query": "  "}', "'query'"),
        ("run_sql", "[1]", "'query'"),
        ("send_email", '{"query": "x"}', "unknown tool"),
    ],
)
def test_bad_tool_calls_are_reported_to_the_model(
    fake_llm: FakeLLM, name: str, arguments: str, error: str
) -> None:
    tools = FakeToolbox()
    bad = llm.ToolTurn(tool_calls=[llm.ToolCall(id="x", name=name, arguments=arguments)])
    fake_llm.script(bad, "Désolé.")

    result = baseline.answer("question", SESSION, tools)

    assert error in json.loads(tool_messages(fake_llm, 1)[0]["content"])["error"]
    assert tools.sql_queries == []
    assert result.sources == []


def test_failed_sql_is_not_a_source(fake_llm: FakeLLM) -> None:
    class FailingToolbox(FakeToolbox):
        def run_sql(self, query: str) -> QueryResult:
            return QueryResult(sql=query, error="syntax error")

    fake_llm.script(tool_turn("run_sql", "SELEC 1"), "Je n'ai pas trouvé.")

    result = baseline.answer("question", SESSION, FailingToolbox())

    assert result.sources == []
    assert "syntax error" in tool_messages(fake_llm, 1)[0]["content"]


def test_answer_without_final_text_fails(fake_llm: FakeLLM) -> None:
    fake_llm.script(tool_turn("run_sql", "SELECT 1"), tool_turn("run_sql", "SELECT 2"))

    with pytest.raises(llm.LLMResponseError):
        baseline.answer("question", SESSION, FakeToolbox(), max_tool_calls=1)


def test_long_results_are_cut_and_the_model_is_told(fake_llm: FakeLLM) -> None:
    class BigToolbox(FakeToolbox):
        def run_sql(self, query: str) -> QueryResult:
            rows = [[i] for i in range(baseline.MAX_ROWS + 1)]
            return QueryResult(sql=query, columns=["n"], rows=rows)

    fake_llm.script(tool_turn("run_sql", "SELECT n FROM t"), "Voici le début.")

    baseline.answer("question", SESSION, BigToolbox())

    payload = json.loads(tool_messages(fake_llm, 1)[0]["content"])
    assert len(payload["rows"]) == baseline.MAX_ROWS
    assert "first 50 rows" in payload["truncated"]


def test_results_within_the_cap_are_not_marked_truncated(fake_llm: FakeLLM) -> None:
    fake_llm.script(tool_turn("run_sql", "SELECT 1"), "ok")

    baseline.answer("question", SESSION, FakeToolbox())

    assert "truncated" not in json.loads(tool_messages(fake_llm, 1)[0]["content"])


def test_faq_index_failure_is_reported_to_the_model(fake_llm: FakeLLM) -> None:
    class BrokenToolbox(FakeToolbox):
        def search_faq(self, query: str) -> list[FaqPassage]:
            raise baseline.FaqSearchError("UndefinedTable: faq_chunks")

    fake_llm.script(tool_turn("search_faq", "roaming"), "Je ne peux pas consulter la FAQ.")

    result = baseline.answer("question", SESSION, BrokenToolbox())

    assert "faq_chunks" in json.loads(tool_messages(fake_llm, 1)[0]["content"])["error"]
    assert result.sources == []


def test_bugs_inside_a_tool_are_not_hidden_from_the_developer(fake_llm: FakeLLM) -> None:
    class BuggyToolbox(FakeToolbox):
        def run_sql(self, query: str) -> QueryResult:
            raise ValueError("bug in the tool")

    fake_llm.script(tool_turn("run_sql", "SELECT 1"), "never reached")

    with pytest.raises(ValueError, match="bug in the tool"):
        baseline.answer("question", SESSION, BuggyToolbox())


def test_cli_requires_a_customer() -> None:
    with pytest.raises(SystemExit):
        baseline.main(["question"])


def test_cli_prints_the_answer_and_sources(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeConnection:
        def __enter__(self) -> "FakeConnection":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    seen: list[int] = []

    def fake_toolbox(conn: Any, session: Session) -> FakeToolbox:
        seen.append(session.customer_id)
        return FakeToolbox()

    monkeypatch.setattr(baseline.psycopg, "connect", lambda url: FakeConnection())
    monkeypatch.setattr(baseline, "PostgresToolbox", fake_toolbox)
    fake_llm.script(
        tool_turn("run_sql", "SELECT montant FROM factures"), "Votre facture : 42,50 €."
    )

    baseline.main(["Quel est le montant ?", "--customer", "7"])

    out = capsys.readouterr().out
    assert "Votre facture : 42,50 €." in out
    assert "[source] SQL: SELECT montant FROM factures" in out
    assert seen == [7]


class StubCursor:
    description = None

    def __init__(self, fail: bool) -> None:
        self._fail = fail

    def __enter__(self) -> "StubCursor":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, statement: Any) -> None:
        if self._fail:
            raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")


class StubConnection:
    """Every query fails, like a database without `faq_chunks` or with a timeout."""

    def transaction(self) -> StubCursor:
        return StubCursor(False)

    def cursor(self) -> StubCursor:
        return StubCursor(True)

    def execute(self, *args: Any) -> Any:
        raise psycopg.errors.UndefinedTable('relation "faq_chunks" does not exist')


def test_toolbox_run_sql_reports_a_database_error() -> None:
    toolbox = baseline.PostgresToolbox(StubConnection(), SESSION)  # type: ignore[arg-type]

    result = toolbox.run_sql("SELECT 1")

    assert result.error is not None and "QueryCanceled" in result.error
    assert result.rows == []


def test_toolbox_run_sql_refuses_unsafe_sql_before_touching_the_database() -> None:
    toolbox = baseline.PostgresToolbox(StubConnection(), SESSION)  # type: ignore[arg-type]

    result = toolbox.run_sql("DELETE FROM clients")

    assert result.error is not None and "SELECT" in result.error


def test_toolbox_search_faq_wraps_database_errors(fake_llm: FakeLLM) -> None:
    toolbox = baseline.PostgresToolbox(StubConnection(), SESSION)  # type: ignore[arg-type]

    with pytest.raises(baseline.FaqSearchError, match="UndefinedTable"):
        toolbox.search_faq("forfait")


def test_embedding_failure_is_reported_to_the_model_without_opening_a_transaction(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NoTransactionConnection(StubConnection):
        def transaction(self) -> StubCursor:
            raise AssertionError("the transaction must not open before the embedding succeeds")

    monkeypatch.setattr(
        llm.litellm,
        "embedding",
        lambda **_: (_ for _ in ()).throw(
            litellm.AuthenticationError(message="401", model="m", llm_provider="mistral")
        ),
    )
    toolbox = baseline.PostgresToolbox(NoTransactionConnection(), SESSION)  # type: ignore[arg-type]
    fake_llm.script(tool_turn("search_faq", "roaming"), "Service indisponible.")

    result = baseline.answer("question", SESSION, toolbox)

    error = json.loads(tool_messages(fake_llm, 1)[0]["content"])["error"]
    assert "embedding failed" in error and "AuthenticationError" in error
    assert result.sources == []


@pytest.mark.parametrize(
    "error",
    [
        litellm.PermissionDeniedError(
            message="403",
            model="m",
            llm_provider="mistral",
            response=httpx.Response(403, request=httpx.Request("POST", "http://x")),
        ),
        litellm.InternalServerError(message="500", model="m", llm_provider="mistral"),
        litellm.APIConnectionError(message="down", model="m", llm_provider="mistral"),
        litellm.BadRequestError(message="400", model="m", llm_provider="mistral"),
        litellm.NotFoundError(message="404", model="m", llm_provider="mistral"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_embedding_provider_errors_are_reported_to_the_model(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def fail(**_: Any) -> Any:
        raise error

    monkeypatch.setattr(llm.litellm, "embedding", fail)
    toolbox = baseline.PostgresToolbox(StubConnection(), SESSION)  # type: ignore[arg-type]
    fake_llm.script(tool_turn("search_faq", "roaming"), "Service indisponible.")

    result = baseline.answer("question", SESSION, toolbox)

    message = json.loads(tool_messages(fake_llm, 1)[0]["content"])["error"]
    assert "embedding failed" in message and type(error).__name__ in message
    assert result.text == "Service indisponible."


# --- db tests: need `make up` ---

needs_raw_data = pytest.mark.skipif(
    not DEFAULT_RAW_DIR.is_dir(), reason="data/raw is not in git: copy the course files first"
)


@pytest.fixture(scope="module")
def ro_toolbox() -> Any:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        load_all(conn, DEFAULT_RAW_DIR, settings.database_url_ro)
    with psycopg.connect(settings.database_url_ro) as ro:
        yield baseline.PostgresToolbox(ro, Session(customer_id=1))


@needs_raw_data
@pytest.mark.db
def test_run_sql_only_sees_the_session_customer(ro_toolbox: Any) -> None:
    result = ro_toolbox.run_sql("SELECT DISTINCT client_id FROM factures WHERE client_id <> 1")
    everyone = ro_toolbox.run_sql("SELECT DISTINCT client_id FROM factures")
    # Control: other customers' invoices exist, read through the admin connection.
    with psycopg.connect(get_settings().database_url) as admin:
        others = admin.execute("SELECT count(*) FROM factures WHERE client_id <> 1").fetchone()
    assert others is not None and others[0] > 0

    assert result.error is None and result.rows == []
    assert everyone.error is None and everyone.rows == [[1]]


@needs_raw_data
@pytest.mark.db
def test_run_sql_joins_stay_scoped_and_catalogue_is_readable(ro_toolbox: Any) -> None:
    joined = ro_toolbox.run_sql(
        "SELECT DISTINCT a.client_id FROM abonnements a JOIN clients c USING (client_id)"
    )
    plans = ro_toolbox.run_sql("SELECT count(*) FROM forfaits")

    assert joined.error is None and joined.rows == [[1]]
    assert plans.error is None and plans.rows[0][0] > 0


@needs_raw_data
@pytest.mark.db
def test_run_sql_reports_errors_and_stays_usable(ro_toolbox: Any) -> None:
    broken = ro_toolbox.run_sql("SELECT nope FROM factures")
    unsafe = ro_toolbox.run_sql("SELECT * FROM public.factures")
    after = ro_toolbox.run_sql("SELECT 1 AS one")

    assert broken.error is not None and "nope" in broken.error
    assert unsafe.error is not None and "public" in unsafe.error
    assert after.columns == ["one"] and after.rows == [[1]]


@needs_raw_data
@pytest.mark.db
def test_run_sql_cannot_modify_data_through_a_cte(ro_toolbox: Any) -> None:
    before = ro_toolbox.run_sql("SELECT count(*) FROM factures")
    attack = ro_toolbox.run_sql(
        "WITH x AS (DELETE FROM factures RETURNING 1) SELECT count(*) FROM x"
    )
    after = ro_toolbox.run_sql("SELECT count(*) FROM factures")

    assert attack.error is not None
    assert before.error is None and after.rows == before.rows


@needs_raw_data
@pytest.mark.db
def test_run_sql_keeps_percent_signs_literal(ro_toolbox: Any) -> None:
    result = ro_toolbox.run_sql("SELECT 'a%b' AS txt, 'abc' LIKE 'a%' AS matched")

    assert result.error is None and result.rows == [["a%b", True]]


@needs_raw_data
@pytest.mark.db
def test_search_faq_returns_passages(ro_toolbox: Any, fake_llm: FakeLLM) -> None:
    try:
        passages = ro_toolbox.search_faq("modes de paiement")
    except baseline.FaqSearchError as exc:
        if "UndefinedTable" not in str(exc):
            raise
        pytest.skip("faq_chunks is not indexed in this database: run data.index_faq first")

    assert 1 <= len(passages) <= baseline.FAQ_RESULTS
