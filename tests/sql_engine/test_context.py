from pathlib import Path
from typing import Any

import pytest

from sql_engine.context import ContextError, dump_context, load_context, parse_context


def _data() -> dict[str, Any]:
    return {
        "name": "demo",
        "tables": [
            {
                "name": "invoices",
                "description": "Monthly invoices",
                "columns": [
                    {"name": "id", "type": "integer"},
                    {
                        "name": "customer_id",
                        "type": "integer",
                        "pii": True,
                        "sample_values": ["1", "2"],
                    },
                ],
            }
        ],
        "glossary": [{"term": "MRR", "definition": "monthly recurring revenue"}],
        "examples": [{"question": "How many invoices?", "sql": "SELECT count(*) FROM invoices"}],
        "policy": {
            "allowed_tables": ["invoices"],
            "row_filter": {"invoices": "customer_id"},
            "max_rows": 50,
        },
    }


def test_parse_valid_context() -> None:
    ctx = parse_context(_data())
    assert ctx.policy.read_only is True
    assert ctx.policy.max_rows == 50
    table = ctx.table("invoices")
    assert table is not None
    column = table.column("customer_id")
    assert column is not None and column.pii is True
    assert ctx.table("nope") is None


def test_load_and_dump_roundtrip(tmp_path: Path) -> None:
    ctx = parse_context(_data())
    path = tmp_path / "ctx.yaml"
    dump_context(ctx, path)
    assert load_context(path) == ctx


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ContextError):
        load_context(tmp_path / "absent.yaml")


def test_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ContextError):
        load_context(path)


def test_policy_unknown_allowed_table() -> None:
    data = _data()
    data["policy"]["allowed_tables"] = ["ghost"]
    with pytest.raises(ContextError, match="unknown table"):
        parse_context(data)


def test_row_filter_unknown_column() -> None:
    data = _data()
    data["policy"]["row_filter"] = {"invoices": "owner"}
    with pytest.raises(ContextError, match="unknown column"):
        parse_context(data)


def test_row_filter_on_table_not_allowed() -> None:
    data = _data()
    data["tables"].append({"name": "notes", "columns": [{"name": "customer_id", "type": "int"}]})
    data["policy"]["row_filter"] = {"notes": "customer_id"}
    with pytest.raises(ContextError, match="not allowed"):
        parse_context(data)


def test_bad_max_rows_and_extra_field_rejected() -> None:
    data = _data()
    data["policy"]["max_rows"] = 0
    with pytest.raises(ContextError):
        parse_context(data)
    data = _data()
    data["surprise"] = 1
    with pytest.raises(ContextError):
        parse_context(data)
