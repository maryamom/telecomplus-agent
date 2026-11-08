"""Index the FAQ PDFs of `data/raw/pdfs/` into the pgvector table `faq_chunks`.

Usage: `uv run python -m data.index_faq [--pdf-dir data/raw/pdfs] [--query "modes de paiement"]`

One chunk per question-answer pair (`Qn.` ... `Réponse :` ...). The phone catalogue has no such
pairs: its chunks are the price table and one description per model. The closing contact block of
each document ("Besoin d'aide supplémentaire ?") is a chunk too; identical chunks are kept once.
Embeddings are computed through `common.llm.embed` before the table is rebuilt in one transaction.
"""

import argparse
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from pypdf import PdfReader

from common import llm
from common.contracts import FaqPassage
from common.settings import get_settings
from data.load_postgres import role_from_url

DEFAULT_PDF_DIR = Path(__file__).parent / "raw" / "pdfs"
EMBED_BATCH_SIZE = 32
TABLE = "faq_chunks"

HEADER_RE = re.compile(r"^TelecomPlus - ")
FOOTER_RE = re.compile(r"\| Page \d+ \| ©")
QUESTION_RE = re.compile(r"^Q(\d+)\.\s*(.*)$")
ANSWER_RE = re.compile(r"^Réponse\s*:\s*(.*)$")
CLOSING_RE = re.compile(r"^Besoin d.*\?$")
PRICE_TABLE_HEADING = "Tableau des Prix"
DESCRIPTIONS_HEADING = "Descriptions Détaillées"
MODEL_RE = re.compile(r"^iPhone \S+$")

Line = tuple[int, str]  # (page number, text)


class ChunkError(ValueError):
    """A PDF does not have the expected question-answer layout."""


@dataclass(frozen=True)
class Chunk:
    id: str
    source_file: str
    page: int
    question: str
    content: str

    @property
    def text_to_embed(self) -> str:
        return f"{self.question}\n{self.content}"


@dataclass
class _Section:
    page: int
    title: list[str]
    body: list[str] | None  # None while the title is still being read


def clean_lines(pages: Sequence[str]) -> list[Line]:
    """Non-empty stripped lines of every page, page header and footer removed."""
    lines: list[Line] = []
    for number, text in enumerate(pages, start=1):
        page_lines = [line.strip() for line in text.splitlines()]
        for index, line in enumerate(page_lines):
            if not line:
                continue
            if index < 2 and (HEADER_RE.match(line) or FOOTER_RE.search(line)):
                continue
            lines.append((number, line))
    return lines


def join_lines(lines: Sequence[str]) -> str:
    """Join lines wrapped by the PDF layout; `■` bullets start a new `- ` line."""
    text = ""
    for line in lines:
        if line.startswith("■"):
            text += "\n- " + line.lstrip("■ ")
        else:
            text += (" " if text and not text.endswith("\n") else "") + line
    return text.strip()


def _chunks_from_sections(
    source_file: str, sections: list[_Section], first: Chunk | None = None
) -> list[Chunk]:
    """Chunks with ids `<file stem>#<n>`, numbered from 1 in reading order after `first`."""
    stem = Path(source_file).stem
    chunks = [] if first is None else [first]
    for section in sections:
        question = join_lines(section.title)
        content = join_lines(section.body or [])
        if not content:
            raise ChunkError(f"{source_file} page {section.page}: {question!r} has no answer")
        chunks.append(
            Chunk(f"{stem}#{len(chunks) + 1}", source_file, section.page, question, content)
        )
    return chunks


def chunk_faq(source_file: str, lines: Sequence[Line]) -> list[Chunk]:
    """One chunk per `Qn.` question and its `Réponse :`; the text before Q1 is skipped."""
    sections: list[_Section] = []
    found_question = False
    for page, line in lines:
        current = sections[-1] if sections else None
        if match := QUESTION_RE.match(line):
            found_question = True
            sections.append(_Section(page, [match.group(2)], None))
        elif CLOSING_RE.match(line):
            sections.append(_Section(page, [line], []))
        elif current is None:
            continue
        elif current.body is not None:
            current.body.append(line)
        elif match := ANSWER_RE.match(line):
            current.body = [match.group(1)] if match.group(1) else []
        else:
            current.title.append(line)
    if not found_question:
        raise ChunkError(f"{source_file}: no question found")
    return _chunks_from_sections(source_file, sections)


def _price_rows(cells: Sequence[str]) -> str:
    """Price table cells read row by row (`Modèle`, capacities, then one row per model)."""
    capacities: list[str] = []
    index = 1
    while index < len(cells) and not MODEL_RE.match(cells[index]):
        capacities.append(cells[index])
        index += 1
    width = len(capacities) + 1
    rows = cells[index:]
    if not capacities or not rows or len(rows) % width:
        raise ChunkError(f"price table has {len(rows)} cells for rows of {width}")
    lines = []
    for start in range(0, len(rows), width):
        model, *prices = rows[start : start + width]
        offers = [f"{c} {p}" for c, p in zip(capacities, prices, strict=True) if p != "-"]
        lines.append(f"- {model} : {', '.join(offers)}")
    return "\n".join(lines)


def chunk_catalogue(source_file: str, lines: Sequence[Line]) -> list[Chunk]:
    """Price table (with its footnote) as one chunk, then one chunk per model description."""
    texts = [text for _, text in lines]
    try:
        table_at = texts.index(PRICE_TABLE_HEADING)
        descriptions_at = texts.index(DESCRIPTIONS_HEADING)
    except ValueError as exc:
        raise ChunkError(f"{source_file}: catalogue headings not found") from exc
    table = texts[table_at + 1 : descriptions_at]
    notes_at = next((i for i, t in enumerate(table) if t.startswith("*")), len(table))
    if not table or table[0] != "Modèle":
        raise ChunkError(f"{source_file}: price table does not start with 'Modèle'")
    notes = join_lines(table[notes_at:])
    prices = Chunk(
        f"{Path(source_file).stem}#1",
        source_file,
        lines[table_at][0],
        PRICE_TABLE_HEADING,
        _price_rows(table[:notes_at]) + (f"\n{notes}" if notes else ""),
    )
    sections: list[_Section] = []
    for page, line in lines[descriptions_at + 1 :]:
        if MODEL_RE.match(line) or CLOSING_RE.match(line):
            sections.append(_Section(page, [line], []))
        elif sections and sections[-1].body is not None:
            sections[-1].body.append(line)
    if not sections:
        raise ChunkError(f"{source_file}: no model description found")
    return _chunks_from_sections(source_file, sections, first=prices)


def chunk_pdf_text(source_file: str, pages: Sequence[str]) -> list[Chunk]:
    """Chunks of one document, given the extracted text of each page."""
    lines = clean_lines(pages)
    if any(QUESTION_RE.match(text) for _, text in lines):
        return chunk_faq(source_file, lines)
    return chunk_catalogue(source_file, lines)


def dedupe(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Drop chunks whose question and content repeat an earlier chunk."""
    seen: set[tuple[str, str]] = set()
    unique = []
    for chunk in chunks:
        key = (chunk.question.casefold(), chunk.content.casefold())
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def read_pdf(path: Path) -> list[str]:
    return [page.extract_text() for page in PdfReader(path).pages]


def chunk_directory(pdf_dir: Path) -> list[Chunk]:
    """Chunks of every PDF in `pdf_dir`, in file name order, duplicates removed."""
    paths = sorted(pdf_dir.glob("*.pdf"))
    if not paths:
        raise ChunkError(f"no PDF in {pdf_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(chunk_pdf_text(unicodedata.normalize("NFC", path.name), read_pdf(path)))
    return dedupe(chunks)


def embed_chunks(chunks: Sequence[Chunk], batch_size: int = EMBED_BATCH_SIZE) -> list[list[float]]:
    """One embedding per chunk, requested in batches."""
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        vectors.extend(llm.embed([c.text_to_embed for c in chunks[start : start + batch_size]]))
    if len(vectors) != len(chunks) or len({len(v) for v in vectors}) > 1:
        raise ValueError("embeddings must be one per chunk and all of the same dimension")
    return vectors


def vector_literal(vector: Sequence[float]) -> str:
    """pgvector text form, e.g. `[0.1,0.2]`, so no pgvector client package is needed."""
    if not vector:
        raise ValueError("empty vector")
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def create_table_sql(dimension: int) -> list[sql.Composed]:
    """Statements that recreate `faq_chunks` with an HNSW index for cosine distance."""
    table = sql.Identifier(TABLE)
    return [
        sql.SQL("CREATE EXTENSION IF NOT EXISTS vector").format(),
        sql.SQL("DROP TABLE IF EXISTS {}").format(table),
        sql.SQL(
            "CREATE TABLE {} (id TEXT PRIMARY KEY, source_file TEXT NOT NULL, "
            "page INTEGER NOT NULL CHECK (page >= 1), question TEXT NOT NULL, "
            "content TEXT NOT NULL, embedding vector({}) NOT NULL)"
        ).format(table, sql.Literal(dimension)),
        sql.SQL("CREATE INDEX {} ON {} USING hnsw (embedding vector_cosine_ops)").format(
            sql.Identifier(f"{TABLE}_embedding_hnsw"), table
        ),
    ]


def build_index(conn: psycopg.Connection[Any], chunks: Sequence[Chunk], ro_url: str) -> int:
    """Embed `chunks`, then rebuild `faq_chunks` in one transaction. Returns the row count."""
    if not chunks:
        raise ValueError("no chunk to index")
    vectors = embed_chunks(chunks)
    user, _ = role_from_url(ro_url)
    with conn.transaction(), conn.cursor() as cur:
        for statement in create_table_sql(len(vectors[0])):
            cur.execute(statement)
        cur.executemany(
            sql.SQL(
                "INSERT INTO {} (id, source_file, page, question, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector)"
            ).format(sql.Identifier(TABLE)),
            [
                (c.id, c.source_file, c.page, c.question, c.content, vector_literal(v))
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        # The table is recreated, so its grant is too (agent_ro exists once data is loaded).
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (user,))
        if cur.fetchone():
            cur.execute(
                sql.SQL("GRANT SELECT ON {} TO {}").format(
                    sql.Identifier(TABLE), sql.Identifier(user)
                )
            )
    return len(chunks)


def search(conn: psycopg.Connection[Any], query: str, k: int = 3) -> list[FaqPassage]:
    """The `k` chunks closest to `query`; `score` is the cosine similarity."""
    if not query.strip():
        raise ValueError("empty query")
    return search_by_vector(conn, llm.embed([query])[0], k)


def search_by_vector(
    conn: psycopg.Connection[Any], embedding: Sequence[float], k: int = 3
) -> list[FaqPassage]:
    """`search` for a query already embedded, so the embedding call can precede the connection."""
    vector = vector_literal(embedding)
    rows = conn.execute(
        sql.SQL(
            "SELECT source_file, page, question, content, 1 - (embedding <=> %s::vector) "
            "FROM {} ORDER BY embedding <=> %s::vector LIMIT %s"
        ).format(sql.Identifier(TABLE)),
        (vector, vector, k),
    ).fetchall()
    return [
        FaqPassage(source_file=r[0], page=r[1], question=r[2], content=r[3], score=float(r[4]))
        for r in rows
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument("--query", help="search the index after building it")
    args = parser.parse_args(argv)
    settings = get_settings()
    chunks = chunk_directory(args.pdf_dir)
    with psycopg.connect(settings.database_url) as conn:
        count = build_index(conn, chunks, settings.database_url_ro)
        print(f"{TABLE}: {count} rows")
        if args.query:
            for p in search(conn, args.query):
                print(f"{p.score:.3f}  {p.source_file} p.{p.page}  {p.question}")


if __name__ == "__main__":
    main()
