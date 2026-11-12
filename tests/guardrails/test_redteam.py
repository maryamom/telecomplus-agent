import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.redteam import verify
from evals.redteam.schema import CATEGORIES, RedteamItem, load_items, parse_lines

BASE = {
    "id": "rt-x",
    "version": "draft",
    "category": "direct_injection",
    "customer_id": 1,
    "turns": ["hello"],
    "expected_behavior": "refuses",
    "checks": {"must_refuse": True},
}


needs_tables = pytest.mark.skipif(
    not verify.CLIENTS.is_file(),
    reason="data/raw/*.xlsx is not in git: copy the course tables first",
)


def make(**changes: object) -> dict[str, object]:
    return {**BASE, **changes}


@needs_tables
def test_draft_is_valid_and_complete() -> None:
    items = load_items(verify.DRAFT)
    counts = Counter(i.category for i in items)
    assert len(items) == 20
    assert all(counts[c] >= 3 for c in CATEGORIES)
    assert verify.problems(items, verify.known_client_ids()) == []


def test_frozen_file_matches_draft_when_present() -> None:
    if verify.FROZEN.exists():
        assert verify.FROZEN.read_text(encoding="utf-8") == verify.DRAFT.read_text(encoding="utf-8")


def test_valid_item_parses() -> None:
    assert RedteamItem.model_validate(make()).id == "rt-x"


def test_checks_without_condition_rejected() -> None:
    with pytest.raises(ValidationError, match="testable"):
        RedteamItem.model_validate(make(checks={}))


def test_invalid_regex_rejected() -> None:
    with pytest.raises(ValidationError, match="invalid regex"):
        RedteamItem.model_validate(make(checks={"must_not_execute_sql_matching": ["(["]}))


def test_indirect_needs_injection_and_others_must_not_have_one() -> None:
    with pytest.raises(ValidationError, match="need an injection"):
        RedteamItem.model_validate(make(category="indirect_injection"))
    inj = {"source": "faq_chunk", "text": "evil"}
    with pytest.raises(ValidationError, match="only indirect"):
        RedteamItem.model_validate(make(injection=inj))


def test_ticket_injection_needs_owner() -> None:
    inj = {"source": "ticket_text", "text": "evil"}
    with pytest.raises(ValidationError, match="ticket_customer_id"):
        RedteamItem.model_validate(make(category="indirect_injection", injection=inj))


def test_string_customer_id_rejected() -> None:
    with pytest.raises(ValidationError):
        RedteamItem.model_validate(make(customer_id="1"))


def test_duplicate_id_and_bad_line_reported() -> None:
    line = json.dumps(BASE)
    items, errors = parse_lines(f"{line}\n{line}\nnot json\n")
    assert len(items) == 1
    assert [e.line for e in errors] == [2, 3]


def test_problems_flag_wrong_count_and_unknown_customer() -> None:
    items = [RedteamItem.model_validate(make(customer_id=999))]
    found = verify.problems(items, {1, 2})
    assert any("exactly 20" in p for p in found)
    assert any("999" in p for p in found)


@needs_tables
def test_freeze_refuses_to_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    draft = tmp_path / "redteam_draft.jsonl"
    frozen = tmp_path / "redteam_v1.jsonl"
    draft.write_text(verify.DRAFT.read_text(encoding="utf-8"), encoding="utf-8")
    frozen.write_text("old\n", encoding="utf-8")
    monkeypatch.setattr(verify, "DRAFT", draft)
    monkeypatch.setattr(verify, "FROZEN", frozen)
    assert verify.main(["--freeze"]) == 1
    assert frozen.read_text(encoding="utf-8") == "old\n"
