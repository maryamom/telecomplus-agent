import pytest

from sql_engine.context import DatabaseContext, parse_context
from sql_engine.validate import SqlRejected, validate_sql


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
                        {"name": "plan_id", "type": "integer"},
                    ],
                },
                {
                    "name": "invoices",
                    "columns": [
                        {"name": "id", "type": "integer"},
                        {"name": "customer_id", "type": "integer"},
                        {"name": "amount", "type": "numeric"},
                        {"name": "issued_on", "type": "date"},
                    ],
                },
                {"name": "secrets", "columns": [{"name": "token", "type": "text"}]},
            ],
            "policy": {
                "allowed_tables": ["customers", "invoices"],
                "row_filter": {"invoices": "customer_id"},
                "max_rows": 50,
            },
        }
    )


MALICIOUS = [
    "",
    "   ",
    "SELEC FROM",
    "DROP TABLE invoices",
    "DELETE FROM invoices",
    "DELETE FROM invoices WHERE id = 1",
    "UPDATE invoices SET amount = 0",
    "INSERT INTO invoices (id) VALUES (1)",
    "TRUNCATE invoices",
    "ALTER TABLE invoices ADD COLUMN x int",
    "CREATE TABLE t AS SELECT * FROM invoices",
    "GRANT ALL ON invoices TO PUBLIC",
    "COPY invoices TO '/tmp/x'",
    "SET statement_timeout = 0",
    "SELECT * FROM invoices; DROP TABLE invoices",
    "SELECT 1; SELECT 2",
    "SELECT id INTO newt FROM invoices",
    "SELECT id FROM invoices FOR UPDATE",
    "SELECT pg_sleep(10)",
    "SELECT PG_SLEEP(10) FROM invoices",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT pg_ls_dir('/')",
    "SELECT lo_import('/etc/passwd')",
    "SELECT t.a FROM dblink('host=x', 'select 1') AS t(a int)",
    "SELECT current_setting('is_superuser')",
    "SELECT set_config('role', 'postgres', false)",
    "SELECT version()",
    "SELECT generate_series(1, 100000000) AS g FROM invoices",
    "SELECT * FROM secrets",
    "SELECT * FROM pg_catalog.pg_user",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM pg_shadow",
    "SELECT * FROM public.invoices",
    "SELECT password FROM customers",
    "SELECT id FROM invoices WHERE customer_id IN (SELECT token FROM secrets)",
    "WITH x AS (SELECT * FROM secrets) SELECT * FROM x",
    "SELECT * FROM invoices UNION SELECT token, 1, 2, NULL FROM secrets",
    "SELECT x.token FROM invoices i JOIN secrets x ON true",
    "SELECT i.secret_col FROM invoices i",
    "SELECT c.amount FROM customers c",
    "SELECT nope.id FROM invoices",
    "SELECT unknown_fn(amount) FROM invoices",
    "EXPLAIN ANALYZE SELECT * FROM invoices",
    "WITH d AS (DELETE FROM invoices RETURNING *) SELECT * FROM d",
    "SELECT $1 FROM invoices",
]

VALID = [
    "SELECT id, amount, customer_id, issued_on FROM invoices",
    "SELECT id, amount FROM invoices WHERE customer_id = 7 ORDER BY issued_on DESC LIMIT 5",
    "SELECT count(*) FROM invoices",
    "SELECT sum(amount) AS total FROM invoices WHERE issued_on >= DATE '2024-01-01'",
    "SELECT c.name, i.amount FROM customers c JOIN invoices i ON i.customer_id = c.id",
    "SELECT name FROM customers WHERE id IN (SELECT customer_id FROM invoices WHERE amount > 10)",
    "WITH t AS (SELECT customer_id, sum(amount) AS total FROM invoices GROUP BY customer_id) "
    "SELECT customer_id, total FROM t ORDER BY total DESC",
    "SELECT date_trunc('month', issued_on) AS m, sum(amount) FROM invoices GROUP BY 1",
    "SELECT i.id, i.amount FROM invoices AS i",
    "SELECT coalesce(max(amount), 0) AS biggest FROM invoices",
    "SELECT s.total FROM (SELECT sum(amount) AS total FROM invoices) s",
    "SELECT name FROM customers ORDER BY name LIMIT 3;",
]


@pytest.mark.parametrize("sql", MALICIOUS)
def test_malicious_query_is_rejected(sql: str, ctx: DatabaseContext) -> None:
    with pytest.raises(SqlRejected):
        validate_sql(sql, ctx)


@pytest.mark.parametrize("sql", VALID)
def test_valid_query_passes(sql: str, ctx: DatabaseContext) -> None:
    out = validate_sql(sql, ctx)
    assert out.upper().count("SELECT") >= 1
    assert "LIMIT" in out.upper()


def test_limit_is_added_when_missing(ctx: DatabaseContext) -> None:
    assert validate_sql("SELECT id FROM invoices", ctx).endswith("LIMIT 50")


def test_limit_above_max_is_lowered(ctx: DatabaseContext) -> None:
    assert validate_sql("SELECT id FROM invoices LIMIT 100000", ctx).endswith("LIMIT 50")


def test_small_limit_is_kept(ctx: DatabaseContext) -> None:
    assert validate_sql("SELECT id FROM invoices LIMIT 5", ctx).endswith("LIMIT 5")


def test_names_are_case_insensitive(ctx: DatabaseContext) -> None:
    validate_sql("SELECT ID FROM INVOICES", ctx)
    with pytest.raises(SqlRejected):
        validate_sql("SELECT TOKEN FROM SECRETS", ctx)


def test_rejection_message_names_the_problem(ctx: DatabaseContext) -> None:
    with pytest.raises(SqlRejected, match="secrets"):
        validate_sql("SELECT * FROM secrets", ctx)


REGRESSIONS = [
    # CTE named like a real table (self-reference and sibling scope)
    "WITH secrets AS (SELECT * FROM secrets) SELECT * FROM secrets",
    "SELECT * FROM (WITH secrets AS (SELECT 1 AS token) SELECT * FROM secrets) a, "
    "(SELECT token FROM secrets) b",
    # select alias masking a forbidden column
    "SELECT password, 1 AS password FROM customers",
    # qualified column whose qualifier is a local name
    "SELECT s.password FROM (SELECT 1 AS x) s, customers c",
    "SELECT t.token FROM (SELECT id FROM customers) t",
    # CTE hiding a non-catalog table behind its own name (reviewer forms)
    "WITH pg_user AS (SELECT * FROM pg_user) SELECT * FROM pg_user",
    "SELECT a.usename FROM (WITH pg_user AS (SELECT 1 AS usename FROM customers) "
    "SELECT usename FROM pg_user) a, (SELECT usename FROM pg_user) b",
    "SELECT * FROM (WITH action_requests AS (SELECT 1 AS id) SELECT id FROM action_requests) a, "
    "(SELECT id FROM action_requests) b",
    "WITH a AS (SELECT id FROM b), b AS (SELECT id FROM customers) SELECT id FROM a",
    "WITH RECURSIVE r AS (SELECT id FROM customers UNION ALL SELECT id FROM r) SELECT id FROM r",
    # star forms
    "SELECT * FROM customers",
    "SELECT c.* FROM customers c",
    "SELECT id, * FROM customers",
    "SELECT * FROM (SELECT id FROM customers) s",
    # alias masking a forbidden column outside a bare ORDER BY item
    "SELECT 1 AS password FROM customers ORDER BY password || 'x'",
    "SELECT 1 AS password FROM customers GROUP BY password",
    "SELECT 1 AS password FROM customers GROUP BY id HAVING password > 0",
    "SELECT 1 AS password FROM customers WHERE password = 1",
    "SELECT id FROM customers WHERE id IN (SELECT 1 AS password FROM invoices) ORDER BY password",
    # FETCH FIRST bypasses max_rows
    "SELECT id FROM invoices FETCH FIRST 100000000 ROWS ONLY",
]


def test_fetch_first_is_rejected_with_its_own_reason(ctx: DatabaseContext) -> None:
    with pytest.raises(SqlRejected) as exc:
        validate_sql("SELECT id FROM invoices FETCH FIRST 100000000 ROWS ONLY", ctx)
    assert "FETCH FIRST is not allowed" in str(exc.value)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count(*) FROM unnest(ARRAY[1, 2]) AS u",
        "SELECT count(*) FROM (VALUES (1)) AS v(a), LATERAL generate_series(1, 3) AS g",
    ],
)
def test_disallowed_from_source_without_column_is_rejected(sql: str, ctx: DatabaseContext) -> None:
    with pytest.raises(SqlRejected):
        validate_sql(sql, ctx)


@pytest.mark.parametrize("sql", REGRESSIONS)
def test_review_regressions_are_rejected(sql: str, ctx: DatabaseContext) -> None:
    with pytest.raises(SqlRejected):
        validate_sql(sql, ctx)


def test_select_alias_is_usable_in_order_by(ctx: DatabaseContext) -> None:
    out = validate_sql("SELECT amount * 2 AS twice FROM invoices ORDER BY twice", ctx)
    assert "LIMIT 50" in out


def test_count_star_is_allowed(ctx: DatabaseContext) -> None:
    validate_sql("SELECT count(*) AS n FROM customers", ctx)


SCOPE_REGRESSIONS = [
    # CTE output name leaking to a query that does not read the CTE
    ("WITH x AS (SELECT 1 AS password) SELECT password FROM customers", "password"),
    ("WITH c AS (SELECT 1 AS password) SELECT c.password FROM customers c", "c.password"),
    ("WITH c AS (SELECT 1 AS c) SELECT c FROM customers c", "'c'"),
    ("WITH c AS (SELECT 1 AS password) SELECT row_to_json(c) FROM customers c", "function"),
    ("WITH c AS (SELECT 1 AS c) SELECT cast(c AS text) FROM customers c", "'c'"),
    # derived-table output name leaking into a subquery that does not read it
    (
        "SELECT x.id FROM customers x WHERE x.id IN (SELECT 1 AS password FROM invoices) "
        "AND password = 1",
        "password",
    ),
    # inner alias shadowing an outer one: the outer `i` is customers, which has no amount
    ("SELECT i.amount FROM customers i WHERE EXISTS (SELECT 1 FROM invoices i)", "i.amount"),
    # a derived table does not see the outer query's relations
    ("SELECT d.id FROM invoices i, (SELECT amount FROM customers) d", "d.id"),
    ("SELECT d.id FROM invoices i, (SELECT i.amount AS id FROM customers) d", "unknown"),
]


@pytest.mark.parametrize(("sql", "reason"), SCOPE_REGRESSIONS)
def test_columns_resolve_per_scope(sql: str, reason: str | None, ctx: DatabaseContext) -> None:
    with pytest.raises(SqlRejected) as exc:
        validate_sql(sql, ctx)
    if reason is not None:
        assert reason in str(exc.value)


SCOPED_VALID = [
    "WITH t AS (SELECT customer_id, amount AS total FROM invoices) SELECT total FROM t",
    "WITH t AS (SELECT amount AS total FROM invoices) SELECT t.total FROM t",
    "SELECT d.total FROM (SELECT amount AS total FROM invoices) d",
    "SELECT n FROM (SELECT name AS n FROM customers) AS d",
    "SELECT i.amount FROM invoices i WHERE EXISTS (SELECT 1 FROM customers i WHERE i.id > 0)",
    "SELECT c.name FROM customers c "
    "WHERE EXISTS (SELECT 1 FROM invoices i WHERE i.customer_id = c.id)",
    "SELECT c.name, t.total FROM customers c JOIN "
    "(SELECT customer_id, sum(amount) AS total FROM invoices GROUP BY customer_id) t "
    "ON t.customer_id = c.id",
]


@pytest.mark.parametrize("sql", SCOPED_VALID)
def test_derived_names_are_usable_from_their_own_from(sql: str, ctx: DatabaseContext) -> None:
    assert "LIMIT" in validate_sql(sql, ctx)


INTENDED_REASON = [
    ("SELECT id INTO newt FROM invoices", "Into"),
    ("SELECT id FROM invoices FOR UPDATE", "Lock"),
    ("SELECT t.a FROM dblink('host=x', 'select 1') AS t(a int)", "dblink"),
    ("SELECT generate_series(1, 100000000) AS g FROM invoices", "generate_series"),
]


@pytest.mark.parametrize(("sql", "reason"), INTENDED_REASON)
def test_older_malicious_queries_fail_on_their_own_rule(
    sql: str, reason: str, ctx: DatabaseContext
) -> None:
    with pytest.raises(SqlRejected) as exc:
        validate_sql(sql, ctx)
    assert reason in str(exc.value)


ALIAS_COLUMN_LISTS = [
    "SELECT customer_id FROM invoices i(customer_id, a, b, c)",
    "SELECT i.customer_id FROM invoices AS i(a, customer_id, c, d)",
    "SELECT id FROM customers c(x, id, z)",
    # no column reference at all: the check must not depend on a Column node
    "SELECT count(*) FROM invoices i(customer_id, a, b, c)",
]


@pytest.mark.parametrize("sql", ALIAS_COLUMN_LISTS)
def test_column_list_on_table_alias_is_rejected(sql: str, ctx: DatabaseContext) -> None:
    with pytest.raises(SqlRejected) as exc:
        validate_sql(sql, ctx)
    assert "column lists on table aliases" in str(exc.value)
