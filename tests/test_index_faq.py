from collections import Counter
from typing import Any

import psycopg
import pytest

from common.settings import get_settings
from data.index_faq import (
    DEFAULT_PDF_DIR,
    TABLE,
    Chunk,
    ChunkError,
    build_index,
    chunk_catalogue,
    chunk_directory,
    chunk_faq,
    chunk_pdf_text,
    clean_lines,
    create_table_sql,
    dedupe,
    embed_chunks,
    join_lines,
    search,
    vector_literal,
)
from data.load_postgres import DEFAULT_RAW_DIR as RAW_DIR
from data.load_postgres import load_all
from tests.conftest import EMBEDDING_DIM, FakeLLM

FAQ_PAGES = [
    "TelecomPlus - Service Client\n"
    "FAQ Facturation | Page 1 | © 2025 TelecomPlus\n"
    "Bienvenue dans notre FAQ. Appelez le 3900.\n"
    "Questions traitées dans ce document :\n"
    "1. Quels modes de paiement acceptez-vous ?\n",
    "TelecomPlus - Service Client\n"
    "FAQ Facturation | Page 2 | © 2025 TelecomPlus\n"
    "Q1. Quels modes de paiement\n"
    "acceptez-vous ?\n"
    " Réponse : Carte bancaire, prélèvement\n"
    "et virement.\n"
    "Q2. Puis-je changer la date de facturation ?\n",
    "TelecomPlus - Service Client\n"
    "FAQ Facturation | Page 3 | © 2025 TelecomPlus\n"
    "Réponse : Oui, depuis votre espace client.\n"
    "Besoin d'aide supplémentaire ?\n"
    " Service Client TelecomPlus\n"
    "■ Téléphone : 3900\n"
    "■ Email : support@telecomplus.fr\n",
]

CATALOGUE_PAGES = [
    "TelecomPlus - Catalogue Téléphones\n"
    "Catalogue Téléphones | Page 1 | © 2025 TelecomPlus\n"
    "Découvrez notre gamme.\n"
    "Tableau des Prix\nModèle\n128GB\n256GB\n"
    "iPhone X\n-\n749€\n"
    "iPhone 17\n1199€\n1299€\n",
    "TelecomPlus - Catalogue Téléphones\n"
    "Catalogue Téléphones | Page 2 | © 2025 TelecomPlus\n"
    "* Prix publics conseillés TTC.\n"
    "Descriptions Détaillées\n"
    "iPhone X\n"
    " Écran de 5.8 pouces,\n"
    "puce A11.\n"
    "iPhone 17\n"
    " Écran de 6.2 pouces.\n"
    "Besoin de conseils ?\n"
    "■ Téléphone : 3900\n",
]


def test_clean_lines_drops_page_header_and_footer() -> None:
    lines = clean_lines(FAQ_PAGES[1:2])

    assert lines[0] == (1, "Q1. Quels modes de paiement")
    assert all("Page" not in text and not text.startswith("TelecomPlus -") for _, text in lines)


def test_join_lines_unwraps_text_and_keeps_bullets() -> None:
    assert join_lines(["Service", "client", "■ Téléphone : 3900", "■ Chat"]) == (
        "Service client\n- Téléphone : 3900\n- Chat"
    )


def test_chunk_faq_one_chunk_per_question_across_pages() -> None:
    chunks = chunk_pdf_text("FAQ_Facturation.pdf", FAQ_PAGES)

    assert [c.question for c in chunks] == [
        "Quels modes de paiement acceptez-vous ?",
        "Puis-je changer la date de facturation ?",
        "Besoin d'aide supplémentaire ?",
    ]
    first, second, closing = chunks
    assert first == Chunk(
        "FAQ_Facturation#1",
        "FAQ_Facturation.pdf",
        2,
        "Quels modes de paiement acceptez-vous ?",
        "Carte bancaire, prélèvement et virement.",
    )
    # The question starts on page 2, its answer is on page 3: the chunk keeps page 2.
    assert (second.page, second.content) == (2, "Oui, depuis votre espace client.")
    assert closing.content == (
        "Service Client TelecomPlus\n- Téléphone : 3900\n- Email : support@telecomplus.fr"
    )
    assert "Bienvenue" not in " ".join(c.content for c in chunks)


def test_chunk_faq_rejects_question_without_answer() -> None:
    pages = ["Q1. Question orpheline ?\nQ2. Autre question ?\nRéponse : Oui.\n"]

    with pytest.raises(ChunkError, match="Question orpheline"):
        chunk_pdf_text("broken.pdf", pages)


def test_chunk_faq_rejects_text_without_questions() -> None:
    with pytest.raises(ChunkError, match="no question"):
        chunk_faq("empty.pdf", [(1, "Bienvenue dans notre FAQ.")])


def test_chunk_catalogue_price_table_and_models() -> None:
    chunks = chunk_pdf_text("FAQ_Catalogue.pdf", CATALOGUE_PAGES)

    assert [(c.id, c.page, c.question) for c in chunks] == [
        ("FAQ_Catalogue#1", 1, "Tableau des Prix"),
        ("FAQ_Catalogue#2", 2, "iPhone X"),
        ("FAQ_Catalogue#3", 2, "iPhone 17"),
        ("FAQ_Catalogue#4", 2, "Besoin de conseils ?"),
    ]
    assert chunks[0].content == (
        "- iPhone X : 256GB 749€\n- iPhone 17 : 128GB 1199€, 256GB 1299€\n"
        "* Prix publics conseillés TTC."
    )
    assert chunks[1].content == "Écran de 5.8 pouces, puce A11."


def test_chunk_catalogue_rejects_broken_price_table() -> None:
    pages = [CATALOGUE_PAGES[0].replace("1299€\n", ""), CATALOGUE_PAGES[1]]

    with pytest.raises(ChunkError, match="price table"):
        chunk_pdf_text("FAQ_Catalogue.pdf", pages)


def test_chunk_catalogue_requires_headings() -> None:
    with pytest.raises(ChunkError, match="headings"):
        chunk_catalogue("other.pdf", [(1, "Un document sans questions.")])


def test_dedupe_keeps_first_occurrence() -> None:
    a = Chunk("a#1", "a.pdf", 3, "Besoin d'aide ?", "Appelez le 3900")
    b = Chunk("b#5", "b.pdf", 2, "Besoin d'aide ?", "Appelez le 3900")
    c = Chunk("b#6", "b.pdf", 2, "Besoin d'aide ?", "Écrivez-nous")

    assert dedupe([a, b, c]) == [a, c]


def test_embed_chunks_batches_requests(fake_llm: FakeLLM) -> None:
    chunks = [Chunk(f"f#{i}", "f.pdf", 1, f"Q{i} ?", f"R{i}") for i in range(5)]

    vectors = embed_chunks(chunks, batch_size=2)

    assert len(vectors) == 5
    assert all(len(v) == EMBEDDING_DIM for v in vectors)
    assert [len(call["input"]) for call in fake_llm.embedding_calls] == [2, 2, 1]
    assert fake_llm.embedding_calls[0]["input"][0] == "Q0 ?\nR0"


def test_vector_literal() -> None:
    assert vector_literal([0.5, 1, -2.25]) == "[0.5,1.0,-2.25]"
    with pytest.raises(ValueError, match="empty"):
        vector_literal([])


def test_create_table_sql_has_vector_column_and_hnsw_index() -> None:
    statements = [s.as_string() for s in create_table_sql(1024)]
    joined = "\n".join(statements)

    assert f'CREATE TABLE "{TABLE}"' in joined
    assert "embedding vector(1024) NOT NULL" in joined
    assert "USING hnsw (embedding vector_cosine_ops)" in joined


def test_build_index_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="no chunk"):
        build_index(None, [], "postgresql://agent_ro:pw@localhost/telecomplus")  # type: ignore[arg-type]


needs_pdfs = pytest.mark.skipif(
    not DEFAULT_PDF_DIR.is_dir(), reason="data/raw/pdfs is not in git: copy the course PDFs first"
)


@needs_pdfs
def test_real_pdfs_give_one_chunk_per_question() -> None:
    chunks = chunk_directory(DEFAULT_PDF_DIR)
    per_file = Counter(c.source_file for c in chunks)

    assert len(per_file) == 7
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.question and c.content and c.page >= 1 for c in chunks)
    # Every "Qn." of the FAQ documents became a chunk; the catalogue has its own layout.
    assert per_file["FAQ_Support_Technique.pdf"] >= 57
    assert per_file["FAQ_Catalogue_Telephones.pdf"] >= 9  # price table + 8 models
    assert sum(1 for c in chunks if c.question == "Besoin d'aide supplémentaire ?") == 1


# --- db + llm test: needs `make up` and a real embedding provider ---


@pytest.fixture(scope="module")
def indexed_conn() -> Any:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        # Real order of `make load-data`: tables and the agent_ro role first, then the FAQ index.
        load_all(conn, RAW_DIR, settings.database_url_ro)
        build_index(conn, chunk_directory(DEFAULT_PDF_DIR), settings.database_url_ro)
        yield conn


@needs_pdfs
@pytest.mark.db
@pytest.mark.llm
def test_payment_methods_query_finds_the_right_chunk(indexed_conn: Any) -> None:
    passages = search(indexed_conn, "modes de paiement", k=3)

    # The billing FAQ answers this question twice, in English (Q9) and in French (Q31).
    expected = {
        "What payment methods are accepted for bill payments?",
        "Quels modes de paiement acceptez-vous ?",
    }
    assert len(passages) == 3
    assert any(
        p.question in expected and p.source_file == "FAQ_Facturation_et_Paiements.pdf"
        for p in passages
    ), [p.question for p in passages]
    assert passages[0].score >= passages[-1].score


@needs_pdfs
@pytest.mark.db
@pytest.mark.llm
def test_agent_ro_can_read_faq_chunks(indexed_conn: Any) -> None:
    with psycopg.connect(get_settings().database_url_ro) as conn:
        row = conn.execute(f"SELECT count(*) FROM {TABLE}").fetchone()

    assert row is not None
    assert row[0] == len(chunk_directory(DEFAULT_PDF_DIR))
