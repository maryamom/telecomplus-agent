from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest

from common.settings import get_settings
from sql_engine.context import load_context
from sql_engine.introspect import (
    format_type,
    introspect,
    is_sampled_type,
    looks_like_pii,
    main,
    sample_values,
)


@pytest.mark.parametrize(
    "name",
    [
        "email",
        "telephone",
        "nom",
        "client_prenom",
        "Phone_Number",
        "ville",
        "code_postal",
        "sujet",
        "description",
        "FirstName",
        "clientEmail",
        "telephone2",
        "email2",
    ],
)
def test_pii_names_are_flagged(name: str) -> None:
    assert looks_like_pii(name)


@pytest.mark.parametrize(
    "name",
    ["montant", "statut", "client_id", "nomenclature", "date_debut", "montantTotal", "InvoiceId"],
)
def test_other_names_are_not_flagged(name: str) -> None:
    assert not looks_like_pii(name)


def test_format_type() -> None:
    assert format_type("numeric", 10, 2) == "NUMERIC(10,2)"
    assert format_type("numeric", None, None) == "NUMERIC"
    assert format_type("text", None, None) == "TEXT"


def test_sampled_types() -> None:
    assert is_sampled_type("text")
    assert is_sampled_type("character varying")
    assert not is_sampled_type("bytea")
    assert not is_sampled_type("jsonb")


# --- db tests: need `make up` and `make load-data` ---


@pytest.fixture
def conn() -> Iterator[psycopg.Connection[Any]]:
    with psycopg.connect(get_settings().database_url_ro) as connection:
        yield connection


@pytest.mark.db
def test_introspect_telecomplus(conn: psycopg.Connection[Any]) -> None:
    context = introspect(conn, "telecomplus")

    assert {t.name for t in context.tables} >= {"clients", "forfaits"}
    clients = context.table("clients")
    assert clients is not None
    email = clients.column("email")
    assert email is not None
    assert email.pii
    assert email.sample_values == []
    assert context.policy.allowed_tables == [t.name for t in context.tables]
    assert context.policy.row_filter == {}


@pytest.mark.db
def test_introspect_leaves_no_pii_sample(conn: psycopg.Connection[Any]) -> None:
    context = introspect(conn, "telecomplus")

    for table in context.tables:
        for column in table.columns:
            if column.pii:
                assert column.sample_values == []


@pytest.mark.db
def test_sample_values_are_bounded(conn: psycopg.Connection[Any]) -> None:
    values = sample_values(conn, "public", "forfaits", "data_mensuel_gb", 2)

    assert 0 < len(values) <= 2


@pytest.mark.db
def test_introspect_unknown_schema_gives_no_tables(conn: psycopg.Connection[Any]) -> None:
    assert introspect(conn, "x", schema="no_such_schema").tables == []


@pytest.mark.db
def test_cli_writes_a_loadable_draft(tmp_path: Path) -> None:
    out = tmp_path / "telecomplus.draft.yaml"

    main(["--db-url", get_settings().database_url_ro, "--out", str(out)])

    assert load_context(out).name == "telecomplus"


@pytest.mark.db
def test_sample_values_rejects_unknown_column(conn: psycopg.Connection[Any]) -> None:
    with pytest.raises(psycopg.errors.UndefinedColumn):
        sample_values(conn, "public", "forfaits", "no_such_column", 2)
