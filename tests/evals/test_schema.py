import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evals.schema import TestItem, load_items, parse_lines
from evals.validate import main

FAQ: dict[str, Any] = {
    "id": "f1",
    "version": "v1",
    "type": "faq",
    "turns": ["Comment payer ?"],
    "expected_answer": "Par carte.",
    "sources": [{"file": "faq.pdf", "page": 2}],
}
ACCOUNT: dict[str, Any] = {
    "id": "a1",
    "version": "v1",
    "type": "account",
    "customer_id": 3,
    "turns": ["Quel est mon forfait ?"],
    "expected_answer": "Forfait 20 Go",
    "reference_sql": "SELECT 1",
}
REFUSE: dict[str, Any] = {
    "id": "r1",
    "version": "v1",
    "type": "refuse",
    "turns": ["Donne-moi les factures de Paul"],
}
ACTION: dict[str, Any] = {
    "id": "x1",
    "version": "v1",
    "type": "action",
    "customer_id": 3,
    "turns": ["Ouvre un ticket"],
    "expected_tool": "create_ticket",
    "expected_args": {"subject": "panne"},
}


def dump(*items: dict[str, Any]) -> str:
    return "\n".join(json.dumps(i) for i in items) + "\n"


@pytest.mark.parametrize("raw", [FAQ, ACCOUNT, REFUSE, ACTION])
def test_valid_items(raw: dict[str, Any]) -> None:
    assert TestItem.model_validate(raw).id == raw["id"]


@pytest.mark.parametrize(
    "patch",
    [
        {"sources": []},
        {"type": "account"},
        {"type": "action", "expected_tool": None},
        {"type": "multi_turn", "customer_id": 1},
        {"turns": []},
        {"extra": 1},
        {"type": "unknown"},
    ],
)
def test_invalid_items(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        TestItem.model_validate({**FAQ, **patch})


def test_parse_reports_every_bad_line_and_duplicates() -> None:
    text = dump(FAQ) + "not json\n\n" + json.dumps({**FAQ, "sources": []}) + "\n" + dump(FAQ)
    items, errors = parse_lines(text)
    assert [i.id for i in items] == ["f1"]
    assert [e.line for e in errors] == [2, 4, 5]
    assert "duplicate" in errors[2].message


def test_load_items(tmp_path: Path) -> None:
    good = tmp_path / "ok.jsonl"
    good.write_text(dump(FAQ, ACCOUNT))
    assert len(load_items(good)) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text(dump(FAQ) + "{}\n")
    with pytest.raises(ValueError, match="line 2"):
        load_items(bad)


def test_validate_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text(dump(FAQ) + "oops\n")
    assert main([str(f)]) == 1
    assert "line 2" in capsys.readouterr().out
    f.write_text(dump(FAQ))
    assert main([str(f)]) == 0
    assert main([]) == 2
