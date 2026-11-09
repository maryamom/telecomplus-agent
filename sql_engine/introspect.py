"""Draft a context file from a live database.

Usage: `uv run python -m sql_engine.introspect --db-url ... --out context/telecomplus.draft.yaml`

Reads `information_schema` and a sample of distinct values per column. Descriptions, glossary,
examples and row filters are left for a human to fill in. Columns whose NAME matches a personal
or free-text word (see `PII_WORDS`) are flagged `pii` and not sampled. This is a name heuristic
only: a personal column with an unexpected name is still sampled, so a human MUST review the
draft (sample values included) before it is committed or used.
"""

import argparse
import re
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from common.settings import get_settings
from sql_engine.context import (
    ColumnContext,
    DatabaseContext,
    PolicyContext,
    TableContext,
    dump_context,
)

DEFAULT_SAMPLE_SIZE = 5
MAX_SAMPLE_LENGTH = 60  # longer values are free text, not useful as examples

# Matched against whole words of the column name (split on `_`), in French and English.
PII_WORDS = frozenset(
    {
        "nom",
        "prenom",
        "name",
        "email",
        "mail",
        "telephone",
        "tel",
        "phone",
        "mobile",
        "adresse",
        "address",
        "iban",
        "password",
        "mdp",
        "birth",
        "naissance",
        "ville",
        "postal",
        "code",
        # free-text columns, which can hold anything a customer typed
        "sujet",
        "description",
    }
)
# Types whose distinct values are worth showing to a model.
_SAMPLED_TYPES = ("character", "text", "integer", "smallint", "bigint", "boolean", "date")


def looks_like_pii(column_name: str) -> bool:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", column_name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return any(word in PII_WORDS for word in re.split(r"[^a-z]+", spaced.lower()))


def format_type(data_type: str, precision: int | None, scale: int | None) -> str:
    if data_type == "numeric" and precision is not None:
        return f"NUMERIC({precision},{scale or 0})"
    return data_type.upper()


def is_sampled_type(data_type: str) -> bool:
    return data_type.lower().startswith(_SAMPLED_TYPES)


def _read_columns(conn: psycopg.Connection[Any], schema: str) -> dict[str, list[tuple[Any, ...]]]:
    rows = conn.execute(
        """
        SELECT c.table_name, c.column_name, c.data_type, c.numeric_precision, c.numeric_scale
        FROM information_schema.columns c
        JOIN information_schema.tables t
          ON t.table_schema = c.table_schema AND t.table_name = c.table_name
        WHERE c.table_schema = %s AND t.table_type = 'BASE TABLE'
        ORDER BY c.table_name, c.ordinal_position
        """,
        (schema,),
    ).fetchall()
    tables: dict[str, list[tuple[Any, ...]]] = {}
    for row in rows:
        tables.setdefault(row[0], []).append(row[1:])
    return tables


def sample_values(
    conn: psycopg.Connection[Any], schema: str, table: str, column: str, size: int
) -> list[str]:
    query = sql.SQL(
        "SELECT DISTINCT {col} FROM {tbl} WHERE {col} IS NOT NULL ORDER BY {col} LIMIT {n}"
    ).format(
        col=sql.Identifier(column),
        tbl=sql.Identifier(schema, table),
        n=sql.Literal(size),
    )
    values = [str(row[0]) for row in conn.execute(query).fetchall()]
    return [v for v in values if len(v) <= MAX_SAMPLE_LENGTH]


def introspect(
    conn: psycopg.Connection[Any],
    name: str,
    schema: str = "public",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> DatabaseContext:
    """Build a draft context: schema catalog and sample values, empty descriptions."""
    tables: list[TableContext] = []
    for table_name, columns in _read_columns(conn, schema).items():
        column_contexts: list[ColumnContext] = []
        for column_name, data_type, precision, scale in columns:
            pii = looks_like_pii(column_name)
            samples = (
                sample_values(conn, schema, table_name, column_name, sample_size)
                if not pii and is_sampled_type(data_type)
                else []
            )
            column_contexts.append(
                ColumnContext(
                    name=column_name,
                    type=format_type(data_type, precision, scale),
                    sample_values=samples,
                    pii=pii,
                )
            )
        tables.append(TableContext(name=table_name, columns=column_contexts))
    return DatabaseContext(
        name=name,
        tables=tables,
        # Row filters are a security decision: a human adds them, the draft grants none.
        policy=PolicyContext(allowed_tables=[t.name for t in tables]),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a draft context YAML from a database.")
    parser.add_argument("--db-url", default=None, help="default: DATABASE_URL_RO from settings")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default=None, help="context name, default: the output file stem")
    parser.add_argument("--schema", default="public")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    args = parser.parse_args(argv)

    db_url = args.db_url or get_settings().database_url_ro
    name = args.name or args.out.name.split(".")[0]
    with psycopg.connect(db_url) as conn:
        context = introspect(conn, name, args.schema, args.sample_size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dump_context(context, args.out)
    print(f"wrote {args.out}: {len(context.tables)} tables")


if __name__ == "__main__":
    main()
