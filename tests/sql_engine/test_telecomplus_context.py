from pathlib import Path

import pytest

from common.settings import get_settings
from sql_engine.context import ContextError, DatabaseContext, load_context
from sql_engine.execute import ExecutionError, execute_sql
from sql_engine.isolate import isolate_sql
from sql_engine.validate import SqlRejected, validate_sql

CONTEXT_PATH = Path(__file__).parents[2] / "context" / "telecomplus.yaml"


@pytest.fixture(scope="module")
def context() -> DatabaseContext:
    return load_context(CONTEXT_PATH)


def test_context_is_complete(context: DatabaseContext) -> None:
    assert len(context.glossary) >= 10
    assert len(context.examples) >= 12
    for table in context.tables:
        assert table.description
        assert all(column.description for column in table.columns), table.name


def test_every_customer_table_is_row_filtered(context: DatabaseContext) -> None:
    customer_tables = {t.name for t in context.tables if t.column("client_id") is not None}
    assert customer_tables == set(context.policy.row_filter)
    assert all(column == "client_id" for column in context.policy.row_filter.values())
    assert context.policy.read_only


def test_pii_columns_have_no_sample_values(context: DatabaseContext) -> None:
    for table in context.tables:
        for column in table.columns:
            if column.pii:
                assert column.sample_values == []


def test_examples_do_not_hardcode_a_customer(context: DatabaseContext) -> None:
    assert all("client_id =" not in e.sql.lower() for e in context.examples)


def test_examples_pass_validation(context: DatabaseContext) -> None:
    for example in context.examples:
        validate_sql(example.sql, context)


def test_unknown_table_is_rejected_by_this_context(context: DatabaseContext) -> None:
    with pytest.raises(SqlRejected):
        validate_sql("SELECT * FROM faq_chunks", context)
    with pytest.raises(SqlRejected):
        validate_sql("SELECT * FROM pg_user", context)


def test_missing_context_file_fails(tmp_path: Path) -> None:
    with pytest.raises(ContextError):
        load_context(tmp_path / "absent.yaml")


@pytest.mark.db
def test_every_example_runs(context: DatabaseContext) -> None:
    url = get_settings().database_url_ro
    for example in context.examples:
        safe = isolate_sql(validate_sql(example.sql, context), context, 1)
        execute_sql(safe, url)


@pytest.mark.db
def test_examples_return_only_the_session_customer(context: DatabaseContext) -> None:
    url = get_settings().database_url_ro
    sql = "SELECT DISTINCT client_id FROM factures"
    safe = isolate_sql(validate_sql(sql, context), context, 1)
    _, rows = execute_sql(safe, url)
    assert rows == [[1]]


@pytest.mark.db
def test_a_broken_example_would_be_detected(context: DatabaseContext) -> None:
    safe = isolate_sql(validate_sql("SELECT montant FROM factures", context), context, 1)
    broken = safe.replace("montant", "montant_inexistant", 1)
    with pytest.raises(ExecutionError):
        execute_sql(broken, get_settings().database_url_ro)
