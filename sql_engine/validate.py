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
        "exploding_generate_series",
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
    catalog_tables = {t.name.lower() for t in context.tables} | allowed
    cte_names = {str(cte.alias).lower() for cte in tree.find_all(exp.CTE)}
    if any(w.args.get("recursive") for w in tree.find_all(exp.With)):
        raise SqlRejected("WITH RECURSIVE is not allowed")
    shadowing = cte_names & catalog_tables
    if shadowing:
        raise SqlRejected(f"CTE name {sorted(shadowing)[0]!r} shadows a table")

    columns_by_table = {t.name.lower(): {c.name.lower() for c in t.columns} for t in context.tables}
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SqlRejected("table-valued functions are not allowed in FROM")
        if table.args.get("db") or table.args.get("catalog"):
            raise SqlRejected(f"schema-qualified table {table.sql(DIALECT)!r} is not allowed")
        alias_node = table.args.get("alias")
        if alias_node is not None and alias_node.columns:
            raise SqlRejected("column lists on table aliases are not allowed")
        name = table.name.lower()
        if name not in _visible_ctes(table) and name not in allowed:
            raise SqlRejected(f"table {table.name!r} is not allowed")
    for select in tree.find_all(exp.Select):
        for source in _from_sources(select):
            if not isinstance(source, (exp.Table, exp.Subquery)):
                raise SqlRejected(f"{type(source).__name__} is not allowed in FROM")

    # Stars would expose columns the allowlist never saw. Only COUNT(*) is fine.
    for star in tree.find_all(exp.Star):
        if not isinstance(star.parent, exp.Count):
            raise SqlRejected("SELECT * and t.* are not allowed, list the columns")

    relations: dict[int, dict[str, set[str]]] = {}
    for column in tree.find_all(exp.Column):
        if column.args.get("db") or column.args.get("catalog"):
            raise SqlRejected(f"schema-qualified column {column.sql(DIALECT)!r} is not allowed")
        scopes = _scope_chain(column)
        for scope in scopes:
            if id(scope) not in relations:
                relations[id(scope)] = _scope_relations(scope, columns_by_table)
        visible = [relations[id(scope)] for scope in scopes]
        qualifier = column.table.lower()
        name = column.name.lower()
        if qualifier:
            # The innermost scope that defines the alias wins (inner shadows outer).
            owner = next((rel[qualifier] for rel in visible if qualifier in rel), None)
            if owner is None:
                raise SqlRejected(f"unknown table or alias {column.table!r}")
            if name not in owner:
                raise SqlRejected(f"column {qualifier}.{name} is not allowed")
        elif not any(name in cols for rel in visible for cols in rel.values()):
            if not _is_own_order_by_alias(column, name):
                raise SqlRejected(f"column {name!r} is not allowed")


def _is_from_source(node: exp.Expr) -> bool:
    return isinstance(node, exp.Subquery) and isinstance(node.parent, (exp.From, exp.Join))


def _scope_chain(node: exp.Expression) -> list[exp.Select]:
    """SELECTs whose FROM a column can see: its own, then enclosing ones for correlated subqueries.

    The walk stops at a CTE body and at a derived table in FROM: neither sees the outer query.
    """
    chain: list[exp.Select] = []
    parent = node.parent
    while parent is not None:
        if isinstance(parent, exp.CTE) or _is_from_source(parent):
            break
        if isinstance(parent, exp.Select):
            chain.append(parent)
        parent = parent.parent
    return chain


def _scope_relations(
    select: exp.Select, columns_by_table: dict[str, set[str]]
) -> dict[str, set[str]]:
    """Relations in this SELECT's own FROM and JOINs: alias -> columns a query may read from it."""
    found: dict[str, set[str]] = {}
    for source in _from_sources(select):
        if isinstance(source, exp.Table):
            name = source.name.lower()
            alias = (source.alias or source.name).lower()
            cte = _visible_ctes(source).get(name)
            if cte is None:
                found[alias] = columns_by_table.get(name, set())
            else:
                renamed = cte.alias_column_names
                found[alias] = {c.lower() for c in renamed} if renamed else _output_names(cte.this)
        elif isinstance(source, exp.Subquery):
            if source.alias:
                renamed = source.args["alias"].columns
                found[source.alias.lower()] = (
                    {c.name.lower() for c in renamed} if renamed else _output_names(source.this)
                )
    return found


def _from_sources(select: exp.Select) -> list[exp.Expression]:
    sources: list[exp.Expression] = []
    from_ = select.args.get("from_")
    if from_ is not None:
        sources.append(from_.this)
    sources.extend(join.this for join in select.args.get("joins") or [])
    return sources


def _output_names(query: exp.Expression | None) -> set[str]:
    return {item.alias_or_name.lower() for item in getattr(query, "selects", [])}


def _visible_ctes(node: exp.Expression) -> dict[str, exp.CTE]:
    """CTEs a table reference can see, by name: those of enclosing WITH clauses, nearest first.

    Inside a CTE body only the CTEs defined before it are visible (non-recursive WITH),
    so `WITH t AS (SELECT * FROM t)` reads the real table `t`, which the allowlist then checks.
    """
    found: dict[str, exp.CTE] = {}
    child: exp.Expr = node
    parent = node.parent
    while parent is not None:
        if isinstance(parent, exp.With):
            # `node` sits inside one CTE body: only earlier siblings are visible.
            for cte in parent.expressions:
                if cte is child:
                    break
                found.setdefault(str(cte.alias).lower(), cte)
        else:
            with_ = parent.args.get("with_")
            # `node` sits in the query body, not inside the WITH clause itself.
            if isinstance(with_, exp.With) and with_ is not child:
                for cte in with_.expressions:
                    found.setdefault(str(cte.alias).lower(), cte)
        child, parent = parent, parent.parent
    return found


def _is_own_order_by_alias(column: exp.Column, name: str) -> bool:
    """True when `column` is a bare ORDER BY item naming an alias of its own SELECT."""
    ordered = column.parent
    if not isinstance(ordered, exp.Ordered):
        return False
    order = ordered.parent
    if not isinstance(order, exp.Order) or not isinstance(order.parent, exp.Query):
        return False
    return any(
        isinstance(item, exp.Alias) and str(item.alias).lower() == name
        for item in order.parent.selects
    )


def _apply_limit(tree: exp.Select, max_rows: int) -> None:
    limit = tree.args.get("limit")
    if (limit is not None and not isinstance(limit, exp.Limit)) or tree.args.get("fetch"):
        raise SqlRejected("FETCH FIRST is not allowed, use LIMIT")
    if limit is None:
        tree.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
        return
    value = limit.expression
    if not (isinstance(value, exp.Literal) and value.is_int) or int(value.name) > max_rows:
        limit.set("expression", exp.Literal.number(max_rows))
