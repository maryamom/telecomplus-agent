"""Static validation of LLM-generated SQL: one read-only SELECT on allowlisted tables and columns.

Nothing here touches the database. `validate_sql` either returns the SQL to run (with a LIMIT)
or raises `SqlRejected` with a reason that can be sent back to the model.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sql_engine.context import DatabaseContext

DIALECT = "postgres"

# Function names refused whatever the case. Prefixes cover whole families (pg_*, lo_*, ...).
DENIED_FUNCTIONS = frozenset(
    {
        "set_config",
        "current_setting",
        "dblink",
        "query_to_xml",
        "table_to_xml",
        "database_to_xml",
        "xpath",
        "txid_current",
        "version",
        "current_version",
        "current_user",
        "session_user",
        "current_database",
        "current_schema",
        "inet_server_addr",
        "inet_client_addr",
        "generate_series",
        "sleep",
    }
)
DENIED_PREFIXES = ("pg_", "lo_", "dblink", "pgp_")

# Functions sqlglot does not model (parsed as Anonymous) that we still accept.
ALLOWED_ANONYMOUS_FUNCTIONS = frozenset({"date_part", "age", "to_char", "make_date", "initcap"})

# Node types that are never acceptable anywhere in the tree.
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Command,
    exp.Copy,
    exp.Set,
    exp.Use,
    exp.Into,
    exp.Lock,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Analyze,
    exp.Describe,
    exp.Parameter,
    exp.SessionParameter,
)


class SqlRejected(ValueError):
    """The query breaks a validation rule. The message says which one."""


def validate_sql(sql: str, context: DatabaseContext) -> str:
    """Return `sql` normalised and limited to `policy.max_rows`, or raise `SqlRejected`."""
    tree = _parse_single_select(sql)
    _reject_forbidden_nodes(tree)
    _check_functions(tree)
    _check_tables_and_columns(tree, context)
    _apply_limit(tree, context.policy.max_rows)
    return tree.sql(dialect=DIALECT)


def _parse_single_select(sql: str) -> exp.Select:
    if not sql or not sql.strip():
        raise SqlRejected("empty query")
    try:
        statements = sqlglot.parse(sql, dialect=DIALECT)
    except SqlglotError as exc:
        raise SqlRejected(f"cannot parse the query: {exc}") from exc
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SqlRejected(f"exactly one statement is allowed, got {len(statements)}")
    tree = statements[0]
    if not isinstance(tree, exp.Select):
        raise SqlRejected(f"only SELECT is allowed, got {type(tree).__name__}")
    return tree


def _reject_forbidden_nodes(tree: exp.Expression) -> None:
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SqlRejected(f"{type(node).__name__} is not allowed in a read-only query")


def _check_functions(tree: exp.Expression) -> None:
    for node in tree.walk():
        if not isinstance(node, exp.Func):
            continue
        anonymous = isinstance(node, exp.Anonymous)
        name = str(node.name).lower() if anonymous else node.sql_name().lower()
        if name in DENIED_FUNCTIONS or name.startswith(DENIED_PREFIXES):
            raise SqlRejected(f"function {name!r} is not allowed")
        if anonymous and name not in ALLOWED_ANONYMOUS_FUNCTIONS:
            raise SqlRejected(f"function {name!r} is not allowed")


def _check_tables_and_columns(tree: exp.Select, context: DatabaseContext) -> None:
    allowed = {t.lower() for t in context.policy.allowed_tables}
    cte_names = {str(cte.alias).lower() for cte in tree.find_all(exp.CTE)}

    alias_to_table: dict[str, str] = {}
    real_tables: set[str] = set()
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SqlRejected("table-valued functions are not allowed in FROM")
        if table.args.get("db") or table.args.get("catalog"):
            raise SqlRejected(f"schema-qualified table {table.sql(DIALECT)!r} is not allowed")
        name = table.name.lower()
        if name in cte_names:
            continue
        if name not in allowed:
            raise SqlRejected(f"table {table.name!r} is not allowed")
        real_tables.add(name)
        alias_to_table[(table.alias or table.name).lower()] = name

    columns_of: dict[str, set[str]] = {}
    for name in real_tables:
        table_ctx = next(t for t in context.tables if t.name.lower() == name)
        columns_of[name] = {c.name.lower() for c in table_ctx.columns}

    # Names introduced by the query itself: select aliases, CTE and derived-table aliases.
    local_names = {str(a.alias).lower() for a in tree.find_all(exp.Alias)} | cte_names
    for sub in tree.find_all(exp.Subquery):
        if sub.alias:
            local_names.add(str(sub.alias).lower())
    for table_alias in tree.find_all(exp.TableAlias):
        local_names |= {c.name.lower() for c in table_alias.columns}
    known_columns: set[str] = set().union(*columns_of.values()) if columns_of else set()

    for column in tree.find_all(exp.Column):
        if column.args.get("db") or column.args.get("catalog"):
            raise SqlRejected(f"schema-qualified column {column.sql(DIALECT)!r} is not allowed")
        qualifier = column.table.lower()
        if qualifier and qualifier not in alias_to_table and qualifier not in local_names:
            raise SqlRejected(f"unknown table or alias {column.table!r}")
        if isinstance(column.this, exp.Star):
            continue
        name = column.name.lower()
        if qualifier in alias_to_table:
            if name not in columns_of[alias_to_table[qualifier]]:
                raise SqlRejected(f"column {qualifier}.{name} is not allowed")
        elif not qualifier and name not in known_columns and name not in local_names:
            raise SqlRejected(f"column {name!r} is not allowed")


def _apply_limit(tree: exp.Select, max_rows: int) -> None:
    limit = tree.args.get("limit")
    if limit is None:
        tree.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
        return
    value = limit.expression
    if not (isinstance(value, exp.Literal) and value.is_int) or int(value.name) > max_rows:
        limit.set("expression", exp.Literal.number(max_rows))
