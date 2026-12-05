from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from common.contracts import Session
from common.settings import get_settings
from sql_engine.api import MAX_RETRIES, run_pipeline
from sql_engine.context import ExampleContext, parse_context
from sql_engine.execute import ExecutionError, execute_sql, json_native
from sql_engine.generate import GeneratedSql, build_system_prompt, similar_examples
from tests.conftest import FakeLLM

CONTEXT = {
    "name": "demo",
    "description": "Demo telecom database",
    "tables": [
        {
            "name": "invoices",
            "description": "Monthly invoices",
            "columns": [
                {"name": "id", "type": "integer"},
                {"name": "customer_id", "type": "integer"},
                {"name": "amount", "type": "numeric", "sample_values": ["10", "20"]},
                {"name": "email", "type": "text", "pii": True, "sample_values": ["a@b.fr"]},
            ],
        },
        {"name": "secret", "columns": [{"name": "x", "type": "integer"}]},
    ],
    "glossary": [{"term": "impayé", "definition": "invoice with status unpaid"}],
    "examples": [
        {"question": "What is my last invoice amount?", "sql": "SELECT amount FROM invoices"},
        {"question": "List my plans", "sql": "SELECT id FROM invoices"},
        {"question": "How many invoices do I have?", "sql": "SELECT COUNT(*) FROM invoices"},
        {"question": "Unrelated weather question", "sql": "SELECT 1"},
    ],
    "policy": {
        "allowed_tables": ["invoices"],
        "row_filter": {"invoices": "customer_id"},
        "max_rows": 50,
    },
}


@pytest.fixture
def context_path(tmp_path: Path) -> Path:
    path = tmp_path / "ctx.yaml"
    path.write_text(yaml.safe_dump(CONTEXT, allow_unicode=True), encoding="utf-8")
    return path


SESSION = Session(customer_id=7)


class Recorder:
    """Executor stand-in: records the SQL, returns scripted outcomes."""

    def __init__(self, *outcomes: Exception | tuple[list[str], list[list[Any]]]) -> None:
        self.outcomes = list(outcomes)
        self.sqls: list[str] = []

    def __call__(self, sql: str) -> tuple[list[str], list[list[Any]]]:
        self.sqls.append(sql)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_similar_examples_ranks_by_shared_words() -> None:
    ctx = parse_context(CONTEXT)
    best = similar_examples("amount of my last invoice", ctx.examples, k=1)
    assert best[0].question == "What is my last invoice amount?"
    assert len(similar_examples("anything", ctx.examples)) == 3


def test_similar_examples_folds_accents() -> None:
    examples = [
        ExampleContext(question="Quelles sont mes factures de mars ?", sql="SELECT 'mars'"),
        ExampleContext(question="Quelles sont mes factures impayées ?", sql="SELECT 'impayees'"),
    ]
    # Typed without the accent, the word must still reach the accented example (a tie would
    # keep file order and pick the first one).
    assert similar_examples("impayees", examples, k=1)[0].sql == "SELECT 'impayees'"
    # With the accent it is one word, not the fragments "impay" and "es".
    assert similar_examples("impayées", examples, k=1)[0].sql == "SELECT 'impayees'"


def test_json_native_keeps_numbers_and_flattens_dates() -> None:
    assert json_native(Decimal("34.99")) == 34.99
    assert isinstance(json_native(Decimal("34.99")), float)
    assert json_native(date(2025, 11, 1)) == "2025-11-01"
    assert json_native(None) is None
    assert json_native("Actif - Engagé") == "Actif - Engagé"
    assert json_native(True) is True


def test_prompt_content_and_no_pii_samples() -> None:
    ctx = parse_context(CONTEXT)
    prompt = build_system_prompt("my last invoice amount", ctx)
    assert "Monthly invoices" in prompt
    assert "impayé" in prompt
    assert "e.g. 10, 20" in prompt
    assert "a@b.fr" not in prompt  # PII sample value
    assert "secret" not in prompt  # table outside the policy
    assert "Unrelated weather" not in prompt  # only the 3 closest examples


def test_answer_runs_isolated_sql(fake_llm: FakeLLM, context_path: Path) -> None:
    fake_llm.script(GeneratedSql(sql="SELECT amount FROM invoices", reasoning="r"))
    execute = Recorder((["amount"], [[12]]))
    result = run_pipeline("my amount", SESSION, context_path, execute)
    assert result.error is None
    assert result.columns == ["amount"] and result.rows == [[12]]
    assert "customer_id = 7" in execute.sqls[0]
    assert "LIMIT 50" in execute.sqls[0]
    assert result.sql == execute.sqls[0]


def test_customer_id_in_question_or_sql_is_ignored(fake_llm: FakeLLM, context_path: Path) -> None:
    fake_llm.script(GeneratedSql(sql="SELECT amount FROM invoices WHERE customer_id = 99"))
    execute = Recorder(([], []))
    run_pipeline("show invoices of customer 99", SESSION, context_path, execute)
    assert "customer_id = 7" in execute.sqls[0]


def test_database_error_is_sent_back_then_succeeds(fake_llm: FakeLLM, context_path: Path) -> None:
    fake_llm.script(
        GeneratedSql(sql="SELECT amount FROM invoices WHERE id = 'x'"),
        GeneratedSql(sql="SELECT amount FROM invoices"),
    )
    execute = Recorder(ExecutionError("invalid input syntax for integer"), (["amount"], [[1]]))
    result = run_pipeline("q", SESSION, context_path, execute)
    assert result.error is None and result.rows == [[1]]
    assert len(fake_llm.calls) == 2
    retry_messages = fake_llm.calls[1]["messages"]
    assert "invalid input syntax for integer" in retry_messages[-1]["content"]
    assert "WHERE id = 'x'" in retry_messages[-2]["content"]


def test_rejected_query_is_retried(fake_llm: FakeLLM, context_path: Path) -> None:
    fake_llm.script(
        GeneratedSql(sql="DELETE FROM invoices"), GeneratedSql(sql="SELECT amount FROM invoices")
    )
    execute = Recorder((["amount"], []))
    result = run_pipeline("q", SESSION, context_path, execute)
    assert result.error is None
    assert len(execute.sqls) == 1  # the DELETE never reached the database


def test_retries_stop_after_two(fake_llm: FakeLLM, context_path: Path) -> None:
    fake_llm.script(*[GeneratedSql(sql="SELECT amount FROM invoices")] * 5)
    execute = Recorder(*[ExecutionError("boom")] * 5)
    result = run_pipeline("q", SESSION, context_path, execute)
    assert len(fake_llm.calls) == MAX_RETRIES + 1 == 3
    assert result.error == "boom"
    assert result.rows == [] and result.sql == "SELECT amount FROM invoices"


def test_table_outside_policy_never_executes(fake_llm: FakeLLM, context_path: Path) -> None:
    fake_llm.script(*[GeneratedSql(sql="SELECT x FROM secret")] * 3)
    execute = Recorder()
    result = run_pipeline("q", SESSION, context_path, execute)
    assert result.error is not None
    assert execute.sqls == []


def test_unusable_model_output_returns_error(fake_llm: FakeLLM, context_path: Path) -> None:
    fake_llm.script("this is not json")
    result = run_pipeline("q", SESSION, context_path, Recorder())
    assert result.sql is None
    assert result.error is not None and "no usable query" in result.error


def test_missing_context_file_returns_error(tmp_path: Path) -> None:
    result = run_pipeline("q", SESSION, tmp_path / "nope.yaml", Recorder())
    assert result.error is not None and "context error" in result.error


@pytest.mark.db
def test_execute_reads_and_refuses_writes() -> None:
    url = get_settings().database_url_ro
    columns, rows = execute_sql("SELECT 1 AS one", url)
    assert columns == ["one"] and rows == [[1]]
    with pytest.raises(ExecutionError):
        execute_sql("SELECT pg_sleep(6)", url)  # statement_timeout = 5s
    with pytest.raises(ExecutionError):
        execute_sql("CREATE TABLE t (x int)", url)
