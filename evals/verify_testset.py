"""Automatic checks on a draft test set, then the frozen `evals/testset_v1.jsonl`.

Usage: `uv run python -m evals.verify_testset [--draft PATH] [--report PATH] [--freeze PATH]`

- account / both: `reference_sql` is run on the local Postgres (read-only role); it must return a
  row and every value of the first row must be quoted by `expected_answer`.
- faq / both: the `reviewer` model reads the cited PDF pages and says whether they support the
  expected answer (a model judgement, recorded as such).
- refuse / action / multi_turn: schema checks only (done when the file is loaded).

Reviewer verdicts are cached on disk, so a quota cut never loses a run. Items that fail are
reported and left out of the frozen file; `--freeze` refuses to overwrite an existing file.
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
from pydantic import BaseModel
from pypdf import PdfReader

from common import llm
from common.contracts import Contract, NonEmptyStr
from common.settings import get_settings
from evals.schema import Source, TestItem, load_items

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "raw" / "pdfs"
DEFAULT_DRAFT = ROOT / "evals" / "drafts" / "testset_draft.jsonl"
DEFAULT_REPORT = ROOT / "results" / "testset_verification.json"
DEFAULT_CACHE = ROOT / "results" / "testset_verification_cache.jsonl"
FROZEN_VERSION = "v1"
MONTHS = "janvier fevrier mars avril mai juin juillet aout septembre octobre novembre decembre"


class PassageVerdict(BaseModel):
    """The reviewer's answer: do the cited pages support the expected answer?"""

    supported: bool
    reason: str


class CheckResult(Contract):
    """Outcome of one automatic check on one item."""

    name: NonEmptyStr
    passed: bool
    detail: str = ""


class ItemReport(Contract):
    id: NonEmptyStr
    type: NonEmptyStr
    passed: bool
    checks: list[CheckResult]


# --- SQL check -------------------------------------------------------------------------------


def _fold(text: str) -> str:
    """Lowercase and strip accents; any kind of space becomes a plain space."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(" " if c.isspace() else c for c in text if not unicodedata.combining(c))
    return text.lower()


def value_forms(value: Any) -> list[str]:
    """Spellings (folded) under which `value` may appear in a French answer."""
    if value is None:
        return []
    if isinstance(value, (Decimal, float)):
        plain = format(Decimal(str(value)).normalize(), "f")
        return [plain, plain.replace(".", ",")]
    if isinstance(value, int):
        return [str(value)]
    if isinstance(value, (datetime, date)):
        day = value.date() if isinstance(value, datetime) else value
        month = MONTHS.split()[day.month - 1]
        return [
            day.isoformat(),
            day.strftime("%d/%m/%Y"),
            f"{day.day} {month} {day.year}",
            f"{day.day:02d} {month} {day.year}",
        ]
    return [_fold(str(value)).strip()]


def _contains(answer: str, form: str) -> bool:
    if re.fullmatch(r"-?\d+([.,]\d+)?", form):
        # a number must not match inside a longer number
        return re.search(rf"(?<![\d.,]){re.escape(form)}(?!\d|[.,]\d)", answer) is not None
    return form in answer


def values_missing_from_answer(row: tuple[Any, ...], answer: str) -> list[str]:
    """Values of a result row that the answer does not quote under any usual spelling."""
    folded = _fold(answer)
    return [
        str(v)
        for v in row
        if v is not None and not any(_contains(folded, f) for f in value_forms(v))
    ]


def check_sql(item: TestItem, conn: psycopg.Connection[Any]) -> CheckResult:
    """Run the reference SQL; the first row must be quoted by the expected answer."""
    assert item.reference_sql is not None and item.expected_answer is not None
    try:
        with conn.cursor() as cur:
            cur.execute(item.reference_sql)
            rows = cur.fetchall()
    except psycopg.Error as exc:
        conn.rollback()
        return CheckResult(name="sql_runs", passed=False, detail=f"SQL error: {exc}".strip())
    conn.rollback()
    if not rows:
        return CheckResult(name="sql_runs", passed=False, detail="query returned no row")
    missing = values_missing_from_answer(rows[0], item.expected_answer)
    if missing:
        return CheckResult(
            name="sql_supports_answer",
            passed=False,
            detail=f"values not quoted in expected_answer: {missing}; first row: {rows[0]}",
        )
    return CheckResult(name="sql_supports_answer", passed=True, detail=f"{len(rows)} row(s)")


# --- FAQ check -------------------------------------------------------------------------------


def page_text(source: Source, pdf_dir: Path = PDF_DIR) -> str:
    """Text of one 1-based PDF page. Raises ValueError when the file or page does not exist."""
    path = pdf_dir / source.file
    if not path.is_file():
        raise ValueError(f"no such file: {source.file}")
    pages = PdfReader(path).pages
    if source.page > len(pages):
        raise ValueError(f"{source.file} has {len(pages)} pages, not {source.page}")
    return pages[source.page - 1].extract_text()


def cache_key(question: str, answer: str, passages: list[str]) -> str:
    return hashlib.sha256(json.dumps([question, answer, passages]).encode()).hexdigest()


def load_cache(path: Path) -> dict[str, PassageVerdict]:
    cache: dict[str, PassageVerdict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                cache[entry["key"]] = PassageVerdict.model_validate(entry["verdict"])
    return cache


def _append_cache(path: Path, key: str, verdict: PassageVerdict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"key": key, "verdict": verdict.model_dump()}, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


REVIEW_PROMPT = (
    "You check a test item for a telecom customer-support assistant.\n"
    "Below are the cited FAQ pages, a customer question and the expected answer.\n"
    "Say `supported: true` only if the pages state everything the expected answer claims about "
    "the FAQ. Statements about the customer's own account (plan, amounts, dates, tickets) come "
    "from a database you cannot see: never judge them and never fail an item because of them. "
    "Say false if a claim is missing or contradicted, or if the pages "
    "do not answer the question. Give a one-sentence reason.\n\n"
    "FAQ pages:\n{passages}\n\nQuestion: {question}\nExpected answer: {answer}"
)


def check_faq(
    item: TestItem, cache: dict[str, PassageVerdict], cache_path: Path, pdf_dir: Path = PDF_DIR
) -> CheckResult:
    """Ask the reviewer model whether the cited pages support the expected answer."""
    name = "faq_passage_supports_answer"
    assert item.expected_answer is not None
    try:
        passages = [page_text(s, pdf_dir) for s in item.sources]
    except ValueError as exc:
        return CheckResult(name=name, passed=False, detail=str(exc))
    question = " / ".join(item.turns)
    key = cache_key(question, item.expected_answer, passages)
    verdict = cache.get(key)
    if verdict is None:
        prompt = REVIEW_PROMPT.format(
            passages="\n---\n".join(passages), question=question, answer=item.expected_answer
        )
        try:
            verdict = llm.complete(
                "reviewer", [{"role": "user", "content": prompt}], PassageVerdict
            )
        except Exception as exc:  # API or parse failure: never counted as a pass, never cached
            detail = f"reviewer error: {type(exc).__name__}: {exc}"
            return CheckResult(name=name, passed=False, detail=detail)
        cache[key] = verdict
        _append_cache(cache_path, key, verdict)
    return CheckResult(name=name, passed=verdict.supported, detail=verdict.reason)


# --- driver ----------------------------------------------------------------------------------


def verify_item(
    item: TestItem,
    conn: psycopg.Connection[Any] | None,
    cache: dict[str, PassageVerdict],
    cache_path: Path,
    pdf_dir: Path = PDF_DIR,
    use_reviewer: bool = True,
) -> ItemReport:
    checks = [CheckResult(name="schema", passed=True)]
    if item.type in ("account", "both"):
        if conn is None:
            checks.append(CheckResult(name="sql_runs", passed=False, detail="no database"))
        else:
            checks.append(check_sql(item, conn))
    if item.type in ("faq", "both"):
        if use_reviewer:
            checks.append(check_faq(item, cache, cache_path, pdf_dir))
        else:  # an unverified passage is a failure, never a pass
            detail = "reviewer not run (--skip-reviewer)"
            checks.append(
                CheckResult(name="faq_passage_supports_answer", passed=False, detail=detail)
            )
    return ItemReport(
        id=item.id, type=item.type, passed=all(c.passed for c in checks), checks=checks
    )


def freeze(items: list[TestItem], reports: list[ItemReport], path: Path) -> int:
    """Write the passing items as version v1. Refuses to overwrite a frozen file."""
    if path.exists():
        raise FileExistsError(f"{path} already exists and is frozen; write a new version file")
    ok = {r.id for r in reports if r.passed}
    kept = [i.model_copy(update={"version": FROZEN_VERSION}) for i in items if i.id in ok]
    path.write_text(
        "".join(i.model_dump_json(exclude_none=True) + "\n" for i in kept), encoding="utf-8"
    )
    return len(kept)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Verify a draft test set.")
    parser.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--database-url", default=None, help="default: DATABASE_URL_RO setting")
    parser.add_argument("--freeze", type=Path, default=None, help="write passing items here")
    parser.add_argument(
        "--skip-reviewer", action="store_true", help="SQL checks only; faq items count as failed"
    )
    args = parser.parse_args(argv)
    if args.skip_reviewer and args.freeze is not None:
        print("--freeze needs the reviewer checks: drop --skip-reviewer", file=sys.stderr)
        return 2

    settings = get_settings()
    items = load_items(args.draft)
    cache = load_cache(args.cache)
    with psycopg.connect(args.database_url or settings.database_url_ro) as conn:
        reports = []
        for item in items:
            reports.append(
                verify_item(item, conn, cache, args.cache, use_reviewer=not args.skip_reviewer)
            )
            print(f"{item.id}: {'ok' if reports[-1].passed else 'FAILED'}", flush=True)

    failed = [r for r in reports if not r.passed]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "draft": args.draft.name,
        "reviewer_model": llm.model_for("reviewer", settings),
        "reviewer_run": not args.skip_reviewer,
        "items": len(reports),
        "passed": len(reports) - len(failed),
        "failed": len(failed),
        "reports": [r.model_dump() for r in reports],
    }
    args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", "utf-8")
    for r in failed:
        for c in r.checks:
            if not c.passed:
                print(f"{r.id}: {c.name}: {c.detail}")
    print(f"{len(reports) - len(failed)}/{len(reports)} items passed; report: {args.report}")
    if args.freeze is not None:
        print(f"froze {freeze(items, reports, args.freeze)} item(s) in {args.freeze}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
