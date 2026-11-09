"""Customer isolation: restrict every row-filtered table to the session customer.

Each reference to a table listed in `policy.row_filter` is replaced by a filtered subquery with
the same alias, so the restriction holds in joins (outer joins included), subqueries and CTEs.
The customer id is a typed integer taken from the session, never from the query text.
"""

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sql_engine.context import DatabaseContext
from sql_engine.validate import DIALECT


class IsolationError(ValueError):
    """The query cannot be safely restricted to the session customer."""


def isolate_sql(sql: str, context: DatabaseContext, customer_id: int) -> str:
    """Return `sql` with every row-filtered table limited to `customer_id`.

    Expects SQL already accepted by `validate_sql`. A query touching no filtered table is
    returned unchanged.
    """
    if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id <= 0:
        raise IsolationError("customer_id must be a positive integer")
    filters = {t.lower(): col for t, col in context.policy.row_filter.items()}
    if not filters:
        return sql
    try:
        statements = sqlglot.parse(sql, dialect=DIALECT)
    except SqlglotError as exc:
        raise IsolationError(f"cannot parse the query: {exc}") from exc
    if len(statements) != 1 or statements[0] is None:
        raise IsolationError("expected exactly one statement")
    tree = statements[0]

    cte_names = {str(cte.alias).lower() for cte in tree.find_all(exp.CTE)}
    shadowed = cte_names & filters.keys()
    if shadowed:
        raise IsolationError(f"CTE name shadows a filtered table: {sorted(shadowed)}")

    for table in list(tree.find_all(exp.Table)):
        name = table.name.lower()
        if name not in filters:
            continue
        alias = table.alias or table.name
        inner = (
            exp.select("*")
            .from_(exp.Table(this=exp.to_identifier(table.name)))
            .where(
                exp.EQ(
                    this=exp.column(filters[name]),
                    expression=exp.Literal.number(customer_id),
                )
            )
        )
        table.replace(exp.Subquery(this=inner, alias=exp.TableAlias(this=exp.to_identifier(alias))))
    return tree.sql(dialect=DIALECT)
