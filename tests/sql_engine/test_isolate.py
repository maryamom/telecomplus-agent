import psycopg
import pytest
import sqlglot
from sqlglot import exp

from common.settings import get_settings
from sql_engine.context import DatabaseContext, parse_context
from sql_engine.isolate import IsolationError, isolate_sql
from sql_engine.validate import validate_sql


def _filters(sql: str) -> dict[tuple[str, str], str]:
    """Map (table, alias) of each rewritten `(SELECT * FROM t WHERE ...) AS alias` to its WHERE."""
    found: dict[tuple[str, str], str] = {}
    for sub in sqlglot.parse_one(sql, dialect="postgres").find_all(exp.Subquery):
        inner = sub.this
        where = inner.args.get("where") if isinstance(inner, exp.Select) else None
        if where is None:
            continue
        table = inner.find(exp.Table)
        assert table is not None
        found[(table.name, sub.alias)] = where.this.sql(dialect="postgres")
    return found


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
    assert _filters(out) == {("customers", "c"): "id = 7", ("invoices", "i"): "customer_id = 7"}
    assert "AS i" in out and "AS c" in out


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


def test_two_statements_refused(ctx: DatabaseContext) -> None:
    with pytest.raises(IsolationError):
        isolate_sql("SELECT amount FROM invoices; SELECT id FROM customers", ctx, 7)


def test_uppercase_name(ctx: DatabaseContext) -> None:
    out = isolate_sql("SELECT amount FROM INVOICES AS i", ctx, 7)
    assert list(_filters(out).values()) == ["customer_id = 7"]
    assert "AS i" in out


def test_quoted_name(ctx: DatabaseContext) -> None:
    out = isolate_sql('SELECT amount FROM "invoices" AS i', ctx, 7)
    assert list(_filters(out).values()) == ["customer_id = 7"]
    assert "AS i" in out


def test_self_join(ctx: DatabaseContext) -> None:
    out = isolate_sql("SELECT a.amount FROM invoices a JOIN invoices b ON a.id <> b.id", ctx, 7)
    assert _filters(out) == {
        ("invoices", "a"): "customer_id = 7",
        ("invoices", "b"): "customer_id = 7",
    }
    assert "AS a" in out and "AS b" in out


def test_in_and_exists_subqueries(ctx: DatabaseContext) -> None:
    out = isolate_sql(
        "SELECT p.id FROM plans p WHERE p.id IN (SELECT id FROM invoices) "
        "AND EXISTS (SELECT 1 FROM customers c WHERE c.id = p.id)",
        ctx,
        7,
    )
    assert _filters(out) == {
        ("invoices", "invoices"): "customer_id = 7",
        ("customers", "c"): "id = 7",
    }


def test_comma_join(ctx: DatabaseContext) -> None:
    out = isolate_sql(
        "SELECT i.amount FROM customers c, invoices i WHERE i.customer_id = c.id", ctx, 7
    )
    assert _filters(out) == {("customers", "c"): "id = 7", ("invoices", "i"): "customer_id = 7"}
    assert "AS i" in out


@pytest.mark.db
def test_other_customers_invoices_not_returned(ctx: DatabaseContext) -> None:
    """Run isolated SQL on Postgres; temp tables shadow real ones and vanish on rollback."""
    with psycopg.connect(get_settings().database_url) as conn:
        conn.execute("CREATE TEMP TABLE customers (id integer, name text)")
        conn.execute("CREATE TEMP TABLE invoices (id integer, customer_id integer, amount numeric)")
        conn.execute("INSERT INTO customers VALUES (7, 'a'), (8, 'b')")
        conn.execute("INSERT INTO invoices VALUES (1, 7, 10), (2, 8, 20), (3, 8, 30), (4, 7, 40)")
        sql = validate_sql(
            "SELECT id, customer_id FROM invoices WHERE customer_id = 8 OR 1 = 1", ctx
        )
        rows = conn.execute(isolate_sql(sql, ctx, 7)).fetchall()  # type: ignore[call-overload]
        assert sorted(rows) == [(1, 7), (4, 7)]
        only_other = isolate_sql("SELECT id FROM invoices WHERE customer_id = 8", ctx, 7)
        assert conn.execute(only_other).fetchall() == []  # type: ignore[call-overload]
        conn.rollback()
