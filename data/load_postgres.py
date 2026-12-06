"""Load the customer Excel tables from `data/raw/` into Postgres and create the read-only role.

Usage: `uv run python -m data.load_postgres [--raw-dir data/raw]`

The load is idempotent: tables are dropped and recreated in one transaction. The `agent_ro` role
(name and password taken from `DATABASE_URL_RO`) gets SELECT on every table and nothing else.
"""

import argparse
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
from openpyxl import load_workbook
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from common.settings import get_settings

DEFAULT_RAW_DIR = Path(__file__).parent / "raw"


@dataclass(frozen=True)
class Column:
    name: str
    sql_type: str  # INTEGER, TEXT, DATE or NUMERIC(p,s)
    nullable: bool = False


@dataclass(frozen=True)
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str


@dataclass(frozen=True)
class Table:
    name: str
    file: str
    columns: tuple[Column, ...]
    primary_key: str
    foreign_keys: tuple[ForeignKey, ...] = ()

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


def _fk_client() -> ForeignKey:
    return ForeignKey("client_id", "clients", "client_id")


MONEY = "NUMERIC(10,2)"

# Parents first: this is the creation and insertion order.
TABLES: tuple[Table, ...] = (
    Table(
        name="forfaits",
        file="forfaits.xlsx",
        primary_key="forfait_id",
        columns=(
            Column("forfait_id", "INTEGER"),
            Column("nom_forfait", "TEXT"),
            Column("data_mensuel_gb", "INTEGER"),
            Column("minutes_incluses", "TEXT"),
            Column("sms_inclus", "TEXT"),
            Column("prix_mensuel", MONEY),
            Column("engagement_mois", "INTEGER"),
        ),
    ),
    Table(
        name="clients",
        file="clients.xlsx",
        primary_key="client_id",
        columns=(
            Column("client_id", "INTEGER"),
            Column("nom", "TEXT"),
            Column("prenom", "TEXT"),
            Column("email", "TEXT"),
            Column("telephone", "TEXT"),  # text: keeps the leading zero
            Column("date_inscription", "DATE"),
            Column("adresse", "TEXT"),
            Column("ville", "TEXT"),
            Column("code_postal", "TEXT"),
        ),
    ),
    Table(
        name="abonnements",
        file="abonnements.xlsx",
        primary_key="abonnement_id",
        foreign_keys=(_fk_client(), ForeignKey("forfait_id", "forfaits", "forfait_id")),
        columns=(
            Column("abonnement_id", "INTEGER"),
            Column("client_id", "INTEGER"),
            Column("forfait_id", "INTEGER"),
            Column("nom_forfait", "TEXT"),
            Column("data_mensuel_gb", "INTEGER"),
            Column("prix_mensuel", MONEY),
            Column("date_debut", "DATE"),
            Column("date_fin", "DATE"),
            Column("statut", "TEXT"),
        ),
    ),
    Table(
        name="consommation",
        file="consommation.xlsx",
        primary_key="consommation_id",
        foreign_keys=(_fk_client(),),
        columns=(
            Column("consommation_id", "INTEGER"),
            Column("client_id", "INTEGER"),
            Column("mois", "TEXT"),  # YYYY-MM
            Column("data_utilise_gb", "NUMERIC(8,2)"),
            Column("minutes_utilisees", "INTEGER"),
            Column("sms_utilises", "INTEGER"),
        ),
    ),
    Table(
        name="factures",
        file="factures.xlsx",
        primary_key="facture_id",
        foreign_keys=(_fk_client(),),
        columns=(
            Column("facture_id", "INTEGER"),
            Column("client_id", "INTEGER"),
            Column("mois", "TEXT"),  # YYYY-MM
            Column("montant", MONEY),
            Column("statut_paiement", "TEXT"),
            Column("date_echeance", "DATE"),
            Column("date_paiement", "DATE", nullable=True),
        ),
    ),
    Table(
        name="tickets_support",
        file="tickets_support.xlsx",
        primary_key="ticket_id",
        foreign_keys=(_fk_client(),),
        columns=(
            Column("ticket_id", "INTEGER"),
            Column("client_id", "INTEGER"),
            Column("categorie", "TEXT"),
            Column("sujet", "TEXT"),
            Column("description", "TEXT"),
            Column("statut", "TEXT"),
            Column("date_creation", "DATE"),
            Column("date_resolution", "DATE", nullable=True),
            Column("priorite", "TEXT"),
        ),
    ),
)


class SchemaMismatchError(ValueError):
    """An Excel file does not match the declared table schema."""


def to_snake_case(header: str) -> str:
    """`"Date de Début"` -> `"date_de_debut"`: accents removed, lower case, `_` separators."""
    ascii_text = unicodedata.normalize("NFKD", header).encode("ascii", "ignore").decode()
    ascii_text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", ascii_text)
    return re.sub(r"[^a-z0-9]+", "_", ascii_text.lower()).strip("_")


def coerce(value: Any, column: Column) -> Any:
    """Convert one Excel cell to the Python value matching the column's SQL type."""
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            value = None
    if value is None:
        if not column.nullable:
            raise SchemaMismatchError(f"column {column.name!r} is empty but NOT NULL")
        return None
    kind = column.sql_type.split("(")[0]
    try:
        if kind == "INTEGER":
            if isinstance(value, float) and not value.is_integer():
                raise ValueError(f"{value} is not an integer")
            return int(value)
        if kind == "NUMERIC":
            return Decimal(str(value))
        if kind == "DATE":
            if isinstance(value, datetime):
                return value.date()
            if isinstance(value, date):
                return value
            return date.fromisoformat(str(value))
        if kind == "TEXT":
            return str(value)
    except (ValueError, ArithmeticError) as exc:
        raise SchemaMismatchError(f"column {column.name!r}: cannot read {value!r}") from exc
    raise SchemaMismatchError(f"unsupported SQL type {column.sql_type!r}")


def rows_from_sheet(rows: Iterable[Sequence[Any]], table: Table) -> list[tuple[Any, ...]]:
    """Check the header row against `table` and return typed data rows, blank rows skipped."""
    iterator = iter(rows)
    try:
        header = next(iterator)
    except StopIteration as exc:
        raise SchemaMismatchError(f"{table.file}: sheet is empty") from exc
    names = [to_snake_case(str(h)) for h in header if h is not None]
    if names != table.column_names:
        raise SchemaMismatchError(
            f"{table.file}: columns {names} do not match expected {table.column_names}"
        )
    width = len(table.columns)
    typed = []
    for row in iterator:
        cells = list(row[:width]) + [None] * (width - len(row))
        if all(c is None or (isinstance(c, str) and not c.strip()) for c in cells):
            continue
        typed.append(tuple(coerce(v, col) for v, col in zip(cells, table.columns, strict=True)))
    return typed


def read_excel(path: Path, table: Table) -> list[tuple[Any, ...]]:
    """Read the first sheet of `path` as typed rows for `table`."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        return rows_from_sheet(workbook.worksheets[0].iter_rows(values_only=True), table)
    finally:
        workbook.close()


def create_table_sql(table: Table) -> sql.Composed:
    """CREATE TABLE statement with NOT NULL, primary key and foreign keys."""
    parts = [
        sql.SQL("{} {}{}").format(
            sql.Identifier(c.name),
            sql.SQL(c.sql_type),
            sql.SQL("" if c.nullable else " NOT NULL"),
        )
        for c in table.columns
    ]
    parts.append(sql.SQL("PRIMARY KEY ({})").format(sql.Identifier(table.primary_key)))
    parts.extend(
        sql.SQL("FOREIGN KEY ({}) REFERENCES {} ({})").format(
            sql.Identifier(fk.column), sql.Identifier(fk.ref_table), sql.Identifier(fk.ref_column)
        )
        for fk in table.foreign_keys
    )
    return sql.SQL("CREATE TABLE {} ({})").format(
        sql.Identifier(table.name), sql.SQL(", ").join(parts)
    )


def insert_sql(table: Table) -> sql.Composed:
    return sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
        sql.Identifier(table.name),
        sql.SQL(", ").join(sql.Identifier(n) for n in table.column_names),
        sql.SQL(", ").join(sql.Placeholder() for _ in table.columns),
    )


def role_from_url(url: str) -> tuple[str, str]:
    """Return (user, password) from a Postgres connection URL."""
    params = conninfo_to_dict(url)
    user, password = params.get("user"), params.get("password")
    if not user or not password:
        raise ValueError("DATABASE_URL_RO must contain a user and a password")
    return str(user), str(password)


def read_only_role_sql(user: str, password: str, database: str) -> list[sql.Composed]:
    """Statements that create (or reset) a login role with SELECT only on schema `public`.

    They run as the database owner, not a superuser, so they also work on managed Postgres.
    """
    role, pwd = sql.Identifier(user), sql.Literal(password)
    return [
        sql.SQL(
            "DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = {}) THEN "
            "CREATE ROLE {} LOGIN; END IF; END $$"
        ).format(sql.Literal(user), role),
        # Managed Postgres (Neon, Cloud SQL...) has no superuser, and only a superuser may even
        # name the SUPERUSER attribute. A new role has none of the elevated attributes by
        # default, so instead of setting them the load refuses a role that already has one.
        sql.SQL(
            "DO $$ BEGIN IF EXISTS (SELECT FROM pg_roles WHERE rolname = {} AND "
            "(rolsuper OR rolcreatedb OR rolcreaterole OR rolbypassrls OR rolreplication)) "
            "THEN RAISE EXCEPTION 'role % has elevated attributes: not read-only', {}; "
            "END IF; END $$"
        ).format(sql.Literal(user), sql.Literal(user)),
        sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(role, pwd),
        # Second barrier: even a wrongly granted write fails inside a read-only transaction.
        sql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(role),
        sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(database), role),
        sql.SQL("REVOKE ALL ON SCHEMA public FROM {}").format(role),
        sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role),
        sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}").format(role),
        sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(role),
        # Tables created later by the loader role (e.g. faq_chunks) are readable too.
        sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {}").format(
            role
        ),
    ]


def load_all(
    conn: psycopg.Connection[Any], raw_dir: Path, ro_url: str, tables: Sequence[Table] = TABLES
) -> dict[str, int]:
    """Recreate every table from its Excel file, then the read-only role. Returns row counts."""
    data = {t.name: read_excel(raw_dir / t.file, t) for t in tables}
    user, password = role_from_url(ro_url)
    with conn.transaction(), conn.cursor() as cur:
        for table in reversed(tables):
            cur.execute(
                sql.SQL("DROP TABLE IF EXISTS {} CASCADE").format(sql.Identifier(table.name))
            )
        for table in tables:
            cur.execute(create_table_sql(table))
            for fk in table.foreign_keys:
                cur.execute(
                    sql.SQL("CREATE INDEX ON {} ({})").format(
                        sql.Identifier(table.name), sql.Identifier(fk.column)
                    )
                )
            cur.executemany(insert_sql(table), data[table.name])
        cur.execute("SELECT current_database()")
        row = cur.fetchone()
        assert row is not None
        for statement in read_only_role_sql(user, password, row[0]):
            cur.execute(statement)
    return {name: len(rows) for name, rows in data.items()}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args(argv)
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        counts = load_all(conn, args.raw_dir, settings.database_url_ro)
    for name, count in counts.items():
        print(f"{name}: {count} rows")


if __name__ == "__main__":
    main()
