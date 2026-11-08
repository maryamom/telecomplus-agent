"""The draft test set: shape, counts, and the SQL cross-check of the builder."""

from collections import Counter
from pathlib import Path

import pytest

from evals.drafts import build_testset_draft as draft
from evals.schema import load_items

DRAFT = Path(draft.OUT)
PDF_DIR = draft.RAW / "pdfs"

needs_pdfs = pytest.mark.skipif(
    not PDF_DIR.is_dir(), reason="data/raw/pdfs is not in git: copy the course PDFs first"
)
needs_tables = pytest.mark.skipif(
    not (draft.RAW / "abonnements.xlsx").is_file(),
    reason="data/raw/*.xlsx is not in git: copy the course tables first",
)


def test_draft_file_loads_with_expected_counts() -> None:
    items = load_items(DRAFT)
    counts = Counter(i.type for i in items)
    assert counts == {
        "faq": 30,
        "account": 25,
        "both": 15,
        "multi_turn": 10,
        "action": 10,
        "refuse": 10,
    }


def test_sql_questions_all_have_reference_sql() -> None:
    sql_items = [i for i in load_items(DRAFT) if i.type in ("account", "both")]
    assert len(sql_items) == 40
    assert all(i.reference_sql for i in sql_items)


@needs_pdfs
def test_every_cited_source_file_exists() -> None:
    for item in load_items(DRAFT):
        for src in item.sources:
            assert (PDF_DIR / src.file).is_file(), (item.id, src.file)


@needs_tables
def test_draft_file_is_in_sync_with_builder() -> None:
    built = {i["id"] for i in draft.build()}
    assert built == {i.id for i in load_items(DRAFT)}


@needs_tables
def test_check_sql_rejects_wrong_value() -> None:
    conn = draft.load_sqlite()
    sql = "SELECT nom_forfait FROM abonnements WHERE client_id = 1"
    draft.check_sql(conn, "ok", sql, ["Essentiel 5GB"])
    with pytest.raises(SystemExit):
        draft.check_sql(conn, "bad", sql, ["Ultra 200GB"])


@needs_tables
def test_check_sql_rejects_empty_result() -> None:
    conn = draft.load_sqlite()
    with pytest.raises(SystemExit):
        draft.check_sql(conn, "empty", "SELECT * FROM clients WHERE client_id = 999", [])
