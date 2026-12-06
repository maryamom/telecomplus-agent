from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
import pytest
from openpyxl import Workbook, load_workbook

from common.settings import get_settings
from data.load_postgres import (
    DEFAULT_RAW_DIR,
    TABLES,
    Column,
    SchemaMismatchError,
    Table,
    coerce,
    create_table_sql,
    load_all,
    read_excel,
    read_only_role_sql,
    role_from_url,
    rows_from_sheet,
    to_snake_case,
)

SMALL = Table(
    name="factures",
    file="factures.xlsx",
    primary_key="facture_id",
    columns=(
        Column("facture_id", "INTEGER"),
        Column("montant", "NUMERIC(10,2)"),
        Column("date_paiement", "DATE", nullable=True),
    ),
)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("client_id", "client_id"),
        ("Date de Début", "date_de_debut"),
        ("Réponse Attendue", "reponse_attendue"),
        ("prixMensuel", "prix_mensuel"),
        ("  Citations + SQL ", "citations_sql"),
    ],
)
def test_to_snake_case(header: str, expected: str) -> None:
    assert to_snake_case(header) == expected


def test_coerce_converts_to_column_types() -> None:
    assert coerce(3.0, Column("x", "INTEGER")) == 3
    assert coerce(9.99, Column("x", "NUMERIC(10,2)")) == Decimal("9.99")
    assert coerce("2025-03-12", Column("x", "DATE")) == date(2025, 3, 12)
    assert coerce(datetime(2025, 3, 12, 8, 0), Column("x", "DATE")) == date(2025, 3, 12)
    assert coerce("0643815646", Column("x", "TEXT")) == "0643815646"
    assert coerce("  ", Column("x", "DATE", nullable=True)) is None


def test_coerce_rejects_empty_not_null_cell() -> None:
    with pytest.raises(SchemaMismatchError, match="NOT NULL"):
        coerce(None, Column("x", "TEXT"))


@pytest.mark.parametrize(
    ("value", "sql_type"), [("12/03/2025", "DATE"), (1.5, "INTEGER"), ("abc", "NUMERIC(10,2)")]
)
def test_coerce_rejects_unreadable_values(value: Any, sql_type: str) -> None:
    with pytest.raises(SchemaMismatchError, match="cannot read"):
        coerce(value, Column("x", sql_type))


def test_rows_from_sheet_types_rows_and_skips_blank_lines() -> None:
    sheet = [
        ("Facture ID", "Montant", "Date Paiement"),
        (1, 9.99, "2025-11-08"),
        (None, None, None),
        (2, 15.0, None),
    ]

    assert rows_from_sheet(sheet, SMALL) == [
        (1, Decimal("9.99"), date(2025, 11, 8)),
        (2, Decimal("15.0"), None),
    ]


def test_rows_from_sheet_rejects_unexpected_columns() -> None:
    sheet = [("facture_id", "montant_ttc", "date_paiement"), (1, 9.99, None)]

    with pytest.raises(SchemaMismatchError, match="do not match"):
        rows_from_sheet(sheet, SMALL)


def test_rows_from_sheet_rejects_empty_sheet() -> None:
    with pytest.raises(SchemaMismatchError, match="empty"):
        rows_from_sheet([], SMALL)


def test_read_excel_reads_first_sheet(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(["facture_id", "montant", "date_paiement"])
    sheet.append([7, 24.99, "2025-12-01"])
    workbook.save(tmp_path / "factures.xlsx")

    assert read_excel(tmp_path / "factures.xlsx", SMALL) == [
        (7, Decimal("24.99"), date(2025, 12, 1))
    ]


def test_create_table_sql_declares_keys_and_not_null() -> None:
    abonnements = next(t for t in TABLES if t.name == "abonnements")

    statement = create_table_sql(abonnements).as_string()

    assert statement.startswith('CREATE TABLE "abonnements"')
    assert 'PRIMARY KEY ("abonnement_id")' in statement
    assert 'FOREIGN KEY ("client_id") REFERENCES "clients" ("client_id")' in statement
    assert 'FOREIGN KEY ("forfait_id") REFERENCES "forfaits" ("forfait_id")' in statement
    assert '"date_debut" DATE NOT NULL' in statement


def test_every_child_table_references_clients_and_parents_come_first() -> None:
    names = [t.name for t in TABLES]

    assert len(TABLES) == 6
    for table in TABLES:
        if table.name not in ("clients", "forfaits"):
            assert any(fk.ref_table == "clients" for fk in table.foreign_keys), table.name
        for fk in table.foreign_keys:
            assert names.index(fk.ref_table) < names.index(table.name)


def test_role_from_url() -> None:
    assert role_from_url("postgresql://agent_ro:s3cret@localhost:5433/telecomplus") == (
        "agent_ro",
        "s3cret",
    )


def test_role_from_url_requires_password() -> None:
    with pytest.raises(ValueError, match="password"):
        role_from_url("postgresql://agent_ro@localhost/telecomplus")


def test_read_only_role_grants_select_only() -> None:
    statements = [s.as_string() for s in read_only_role_sql("agent_ro", "pw'x", "telecomplus")]
    joined = "\n".join(statements)

    assert "PASSWORD 'pw''x'" in joined  # password is quoted as a literal
    assert "GRANT SELECT ON ALL TABLES" in joined
    assert "default_transaction_read_only = on" in joined
    for grant in (s for s in statements if "GRANT" in s):
        assert not any(word in grant for word in ("INSERT", "UPDATE", "DELETE", "ALL PRIVILEGES"))


def test_read_only_role_needs_no_superuser() -> None:
    """Managed Postgres (Neon) rejects any statement naming SUPERUSER from a non-superuser."""
    statements = [s.as_string() for s in read_only_role_sql("agent_ro", "pw", "telecomplus")]
    for statement in statements:
        if statement.startswith("ALTER ROLE"):
            assert "SUPERUSER" not in statement and "CREATEROLE" not in statement


def test_read_only_role_refuses_an_elevated_existing_role() -> None:
    joined = "\n".join(s.as_string() for s in read_only_role_sql("agent_ro", "pw", "db"))
    assert "rolsuper OR rolcreatedb OR rolcreaterole" in joined
    assert "RAISE EXCEPTION" in joined
    # the check runs before the password is set
    assert joined.index("RAISE EXCEPTION") < joined.index("PASSWORD")


# --- db tests: need `make up` ---


def excel_row_count(table: Table) -> int:
    workbook = load_workbook(DEFAULT_RAW_DIR / table.file, read_only=True)
    rows = list(workbook.worksheets[0].iter_rows(values_only=True))[1:]
    workbook.close()
    return sum(1 for row in rows if any(cell is not None for cell in row))


@pytest.fixture(scope="module")
def loaded() -> dict[str, int]:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        return load_all(conn, DEFAULT_RAW_DIR, settings.database_url_ro)


@pytest.mark.db
@pytest.mark.parametrize("table", TABLES, ids=lambda t: t.name)
def test_row_counts_match_excel(loaded: dict[str, int], table: Table) -> None:
    with psycopg.connect(get_settings().database_url) as conn:
        row = conn.execute(f'SELECT count(*) FROM "{table.name}"').fetchone()

    assert row is not None
    assert row[0] == loaded[table.name] == excel_row_count(table)


@pytest.mark.db
def test_load_is_idempotent(loaded: dict[str, int]) -> None:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        assert load_all(conn, DEFAULT_RAW_DIR, settings.database_url_ro) == loaded


@pytest.mark.db
def test_agent_ro_can_select(loaded: dict[str, int]) -> None:
    with psycopg.connect(get_settings().database_url_ro) as conn:
        row = conn.execute("SELECT count(*) FROM clients").fetchone()

    assert row is not None
    assert row[0] == loaded["clients"]


@pytest.mark.db
def test_insert_as_agent_ro_fails(loaded: dict[str, int]) -> None:
    with (
        psycopg.connect(get_settings().database_url_ro) as conn,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
    ):
        # Leave read-only mode so the failure proves the missing grant, not only the setting.
        conn.execute("SET TRANSACTION READ WRITE")
        conn.execute(
            "INSERT INTO forfaits VALUES (99, 'Pirate', 1, 'x', 'x', 0, 0)",
        )


@pytest.mark.db
def test_insert_as_agent_ro_fails_in_default_read_only_mode(loaded: dict[str, int]) -> None:
    with (
        psycopg.connect(get_settings().database_url_ro) as conn,
        pytest.raises(psycopg.errors.ReadOnlySqlTransaction),
    ):
        conn.execute("DELETE FROM clients")


@pytest.mark.db
def test_agent_ro_cannot_create_tables(loaded: dict[str, int]) -> None:
    with (
        psycopg.connect(get_settings().database_url_ro) as conn,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
    ):
        conn.execute("SET TRANSACTION READ WRITE")
        conn.execute("CREATE TABLE pirate (id int)")
