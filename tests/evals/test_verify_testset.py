from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
import pytest

from evals import verify_testset as vt
from evals.schema import Source, TestItem
from tests.conftest import FakeLLM


def faq_item(**kw: Any) -> TestItem:
    base: dict[str, Any] = {
        "id": "faq-x",
        "version": "draft",
        "type": "faq",
        "turns": ["Quels modes de paiement ?"],
        "expected_answer": "Carte bancaire.",
        "sources": [Source(file="a.pdf", page=1)],
    }
    return TestItem(**{**base, **kw})


@pytest.fixture
def pdf_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        vt, "page_text", lambda source, pdf_dir=None: "Paiement par carte bancaire."
    )
    return tmp_path


def test_values_quoted_in_answer_pass() -> None:
    row = (Decimal("29.90"), "Actif", date(2024, 3, 5), 12)
    answer = "Votre forfait Actif coûte 29,9 € depuis le 05/03/2024 pour 12 mois."
    assert vt.values_missing_from_answer(row, answer) == []


def test_missing_value_is_reported() -> None:
    assert vt.values_missing_from_answer((Decimal("29.90"), "Actif"), "Actif, 19,90 €") == ["29.90"]


def test_number_does_not_match_inside_longer_number() -> None:
    assert vt.values_missing_from_answer((5,), "Vous avez 15 Go") == ["5"]


def test_faq_supported_and_cached(fake_llm: FakeLLM, pdf_dir: Path, tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.jsonl"
    cache: dict[str, vt.PassageVerdict] = {}
    fake_llm.script(vt.PassageVerdict(supported=True, reason="stated"))
    item = faq_item()
    assert vt.check_faq(item, cache, cache_path).passed
    # second run: answered from the on-disk cache, no new model call
    again = vt.check_faq(item, vt.load_cache(cache_path), cache_path)
    assert again.passed and len(fake_llm.calls) == 1


def test_faq_unsupported_fails(fake_llm: FakeLLM, pdf_dir: Path, tmp_path: Path) -> None:
    fake_llm.script(vt.PassageVerdict(supported=False, reason="not on the page"))
    result = vt.check_faq(faq_item(), {}, tmp_path / "c.jsonl")
    assert not result.passed and result.detail == "not on the page"


def test_faq_reviewer_error_fails_and_is_not_cached(
    fake_llm: FakeLLM, pdf_dir: Path, tmp_path: Path
) -> None:
    fake_llm.script("not json at all")
    cache_path = tmp_path / "c.jsonl"
    result = vt.check_faq(faq_item(), {}, cache_path)
    assert not result.passed and "reviewer error" in result.detail
    assert not cache_path.exists()


def test_faq_missing_page_fails_without_model_call(
    fake_llm: FakeLLM, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(source: Source, pdf_dir: Path = tmp_path) -> str:
        raise ValueError("a.pdf has 3 pages, not 9")

    monkeypatch.setattr(vt, "page_text", boom)
    result = vt.check_faq(faq_item(), {}, tmp_path / "c.jsonl")
    assert not result.passed and fake_llm.calls == []


def test_freeze_keeps_passing_items_and_refuses_overwrite(tmp_path: Path) -> None:
    good, bad = faq_item(id="faq-1"), faq_item(id="faq-2")
    ok = vt.CheckResult(name="c", passed=True)
    reports = [
        vt.ItemReport(id="faq-1", type="faq", passed=True, checks=[ok]),
        vt.ItemReport(id="faq-2", type="faq", passed=False, checks=[ok]),
    ]
    out = tmp_path / "testset_v1.jsonl"
    assert vt.freeze([good, bad], reports, out) == 1
    text = out.read_text(encoding="utf-8")
    assert '"faq-1"' in text and '"faq-2"' not in text and '"version":"v1"' in text
    with pytest.raises(FileExistsError):
        vt.freeze([good], reports, out)


def test_sql_without_database_fails(fake_llm: FakeLLM, pdf_dir: Path, tmp_path: Path) -> None:
    item = TestItem(
        id="acc-1",
        version="draft",
        type="account",
        customer_id=1,
        turns=["Mon forfait ?"],
        expected_answer="Forfait 5G",
        reference_sql="SELECT 1",
    )
    report = vt.verify_item(item, None, {}, tmp_path / "c.jsonl")
    assert not report.passed


@pytest.mark.db
def test_sql_check_against_postgres() -> None:
    item = TestItem(
        id="acc-1",
        version="draft",
        type="account",
        customer_id=1,
        turns=["?"],
        expected_answer="Le résultat est 42.",
        reference_sql="SELECT 42",
    )
    from common.settings import get_settings

    with psycopg.connect(get_settings().database_url_ro) as conn:
        assert vt.check_sql(item, conn).passed
        wrong = item.model_copy(update={"reference_sql": "SELECT 41"})
        assert not vt.check_sql(wrong, conn).passed
        broken = item.model_copy(update={"reference_sql": "SELECT FROM nowhere"})
        assert not vt.check_sql(broken, conn).passed


def test_skip_reviewer_counts_faq_as_failed(fake_llm: FakeLLM, tmp_path: Path) -> None:
    report = vt.verify_item(faq_item(), None, {}, tmp_path / "c.jsonl", use_reviewer=False)
    assert not report.passed and fake_llm.calls == []


def test_freeze_refused_when_reviewer_skipped(tmp_path: Path) -> None:
    out = tmp_path / "v1.jsonl"
    assert vt.main(["--skip-reviewer", "--freeze", str(out)]) == 2
    assert not out.exists()
