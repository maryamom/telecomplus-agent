from decimal import Decimal
from pathlib import Path

import pytest

from common.settings import get_settings
from data.second_db.load_chinook import (
    DUMP_PATH,
    chinook_ro_url,
    strip_database_statements,
    url_for_database,
)
from evals.second_db.run_accuracy import (
    CONTEXT_PATH,
    QUESTIONS_PATH,
    Question,
    is_provider_error,
    load_questions,
    rows_match,
    split_runnable,
    summarise,
)
from sql_engine.context import load_context
from sql_engine.execute import execute_sql
from sql_engine.validate import SqlRejected, validate_sql


def test_database_statements_are_stripped() -> None:
    script = (
        "/* a /* b */\nDROP DATABASE IF EXISTS chinook;\nCREATE DATABASE chinook;\n"
        "\\c chinook;\nCREATE TABLE t (x INT);\n"
    )
    cleaned = strip_database_statements(script)
    assert "DATABASE" not in cleaned.upper()
    assert "\\c" not in cleaned
    assert "CREATE TABLE t" in cleaned


def test_real_dump_has_no_database_statement_left() -> None:
    cleaned = strip_database_statements(DUMP_PATH.read_text(encoding="utf-8"))
    assert "DATABASE" not in cleaned.upper()
    assert "CREATE TABLE track" in cleaned


def test_url_points_to_the_other_database() -> None:
    url = url_for_database("postgresql://u:p@localhost:5432/telecomplus", "chinook")
    assert "dbname=chinook" in url
    assert "telecomplus" not in url


def test_rows_match_ignores_order_types_and_precision() -> None:
    assert rows_match([[1, "a"], [2, "b"]], [[2.0, "b"], [Decimal("1.00"), "a"]])


def test_rows_match_detects_differences() -> None:
    assert not rows_match([[1]], [[2]])
    assert not rows_match([[1]], [[1], [1]])
    assert not rows_match([[1, "a"]], [["a", 1]])


def test_questions_file_is_well_formed() -> None:
    questions = load_questions()
    assert len(questions) == 20
    assert len({q.id for q in questions}) == 20
    context = load_context(CONTEXT_PATH)
    for q in questions:
        validate_sql(q.reference_sql, context)


def test_examples_do_not_leak_the_evaluation_questions() -> None:
    context = load_context(CONTEXT_PATH)
    asked = {q.question.lower() for q in load_questions()}
    sql = {q.reference_sql.lower() for q in load_questions()}
    for example in context.examples:
        assert example.question.lower() not in asked
        assert example.sql.lower() not in sql


def test_context_is_complete() -> None:
    context = load_context(CONTEXT_PATH)
    assert len(context.glossary) >= 10
    assert context.examples
    assert context.policy.read_only
    for table in context.tables:
        assert table.description
        assert all(c.description for c in table.columns), table.name
        for column in table.columns:
            if column.pii:
                assert column.sample_values == []


def test_context_rejects_a_table_outside_chinook() -> None:
    context = load_context(CONTEXT_PATH)
    with pytest.raises(SqlRejected):
        validate_sql("SELECT * FROM clients", context)


def test_provider_error_detection_and_summary() -> None:
    items = [
        {"id": "a", "correct": True, "error": None},
        {"id": "b", "correct": False, "error": "generation failed: RateLimitError"},
    ]
    assert not is_provider_error(items[0])
    assert is_provider_error(items[1])
    summary = summarise(items, [{"id": "c", "error": "boom"}])
    assert summary["questions_kept"] == 2
    assert summary["questions_written"] == 3
    assert summary["execution_accuracy"] == 0.5
    assert summary["provider_errors"] == ["b"]
    assert summary["sql_engine_lines_changed"] == 0


@pytest.mark.db
def test_reference_queries_with_a_broken_one_are_dropped() -> None:
    url = chinook_ro_url(get_settings().database_url_ro)
    good = Question(id="g", question="q", reference_sql="SELECT 1")
    bad = Question(id="b", question="q", reference_sql="SELECT * FROM no_such_table")
    kept, dropped = split_runnable([good, bad], url)
    assert [q.id for q, _ in kept] == ["g"]
    assert [d["id"] for d in dropped] == ["b"]


@pytest.mark.db
def test_every_reference_query_and_example_runs_on_chinook() -> None:
    url = chinook_ro_url(get_settings().database_url_ro)
    kept, dropped = split_runnable(load_questions(QUESTIONS_PATH), url)
    assert dropped == []
    assert len(kept) == 20
    for example in load_context(CONTEXT_PATH).examples:
        execute_sql(example.sql, url)


@pytest.mark.db
def test_chinook_read_role_cannot_write() -> None:
    url = chinook_ro_url(get_settings().database_url_ro)
    with pytest.raises(Exception):  # noqa: B017 - any refusal by the database is the point
        execute_sql("DELETE FROM track", url)


def test_dump_file_is_in_place() -> None:
    assert isinstance(DUMP_PATH, Path)
    assert DUMP_PATH.exists()
