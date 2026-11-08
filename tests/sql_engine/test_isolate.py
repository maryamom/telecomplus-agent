import pytest

from sql_engine.context import DatabaseContext, parse_context
from sql_engine.isolate import IsolationError, isolate_sql
from sql_engine.validate import validate_sql


@pytest.fixture
def ctx() -> DatabaseContext:
    return parse_context(
        {
            "name": "demo",
            "tables": [
                {
                    "name": "customers",
                    "columns": [
                        {"name": "id", "type": "integer"},
                        {"name": "name", "type": "text"},
                    ],
                },
                {
                    "name": "invoices",
                    "columns": [
                        {"name": "id", "type": "integer"},
                        {"name": "customer_id", "type": "integer"},
                        {"name": "amount", "type": "numeric"},
                    ],
                },
                {"name": "plans", "columns": [{"name": "id", "type": "integer"}]},
            ],
            "policy": {
                "allowed_tables": ["customers", "invoices", "plans"],
                "row_filter": {"invoices": "customer_id", "customers": "id"},
            },
        }
    )


def test_unfiltered_query_unchanged(ctx: DatabaseContext) -> None:
    sql = "SELECT id FROM plans LIMIT 10"
    assert isolate_sql(sql, ctx, 7) == sql


def test_simple_filter(ctx: DatabaseContext) -> None:
    out = isolate_sql("SELECT amount FROM invoices", ctx, 7)
    assert "customer_id = 7" in out


def test_alias_and_join(ctx: DatabaseContext) -> None:
    out = isolate_sql(
        "SELECT i.amount FROM customers c LEFT JOIN invoices i ON i.customer_id = c.id", ctx, 7
    )
    assert "customer_id = 7" in out and "id = 7" in out
    assert out.count("SELECT * FROM") == 2


def test_subquery_and_cte(ctx: DatabaseContext) -> None:
    out = isolate_sql(
        "WITH x AS (SELECT amount FROM invoices) SELECT * FROM x "
        "WHERE amount > (SELECT AVG(amount) FROM invoices)",
        ctx,
        7,
    )
    assert out.count("customer_id = 7") == 2


def test_other_customer_in_where_stays_restricted(ctx: DatabaseContext) -> None:
    out = isolate_sql("SELECT amount FROM invoices WHERE customer_id = 8 OR 1 = 1", ctx, 7)
    assert "customer_id = 7" in out
    assert out.index("customer_id = 7") < out.index("customer_id = 8")


def test_works_after_validate(ctx: DatabaseContext) -> None:
    out = isolate_sql(validate_sql("SELECT amount FROM invoices", ctx), ctx, 7)
    assert "customer_id = 7" in out and "LIMIT 100" in out


@pytest.mark.parametrize("bad", [0, -1, True, "7", None, 7.0])
def test_bad_customer_id_refused(ctx: DatabaseContext, bad: object) -> None:
    with pytest.raises(IsolationError):
        isolate_sql("SELECT amount FROM invoices", ctx, bad)  # type: ignore[arg-type]


def test_cte_shadowing_filtered_table_refused(ctx: DatabaseContext) -> None:
    with pytest.raises(IsolationError):
        isolate_sql("WITH invoices AS (SELECT 1 AS amount) SELECT amount FROM invoices", ctx, 7)


def test_unparsable_refused(ctx: DatabaseContext) -> None:
    with pytest.raises(IsolationError):
        isolate_sql("SELEC FROM (", ctx, 7)
