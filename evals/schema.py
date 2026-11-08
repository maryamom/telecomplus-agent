"""Format of one evaluation test item and a JSONL loader that reports every invalid line."""

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, ValidationError, model_validator

from common.contracts import Contract, NonEmptyStr

ItemType = Literal["faq", "account", "both", "multi_turn", "action", "refuse"]


class Source(Contract):
    """A passage of a FAQ PDF: file name and 1-based page."""

    file: NonEmptyStr
    page: int = Field(ge=1)


class TestItem(Contract):
    """One evaluation question. Which optional fields are required depends on `type`."""

    __test__ = False  # not a pytest class

    id: NonEmptyStr
    version: NonEmptyStr
    type: ItemType
    customer_id: int | None = Field(default=None, gt=0, strict=True)
    turns: list[NonEmptyStr] = Field(min_length=1)
    expected_answer: str | None = None
    reference_sql: str | None = None
    expected_tool: str | None = None
    expected_args: dict[str, Any] | None = None
    sources: list[Source] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_type_rules(self) -> Self:
        t = self.type
        if t in ("account", "both", "action", "multi_turn") and self.customer_id is None:
            raise ValueError(f"{t} items need a customer_id")
        if t in ("account", "both") and not self.reference_sql:
            raise ValueError(f"{t} items need a reference_sql")
        if t == "faq" and not self.sources:
            raise ValueError("faq items need at least one source")
        if t == "action" and not self.expected_tool:
            raise ValueError("action items need an expected_tool")
        if t == "multi_turn" and len(self.turns) < 2:
            raise ValueError("multi_turn items need at least 2 turns")
        if t in ("faq", "account", "both", "multi_turn") and not self.expected_answer:
            raise ValueError(f"{t} items need an expected_answer")
        if self.expected_args is not None and not self.expected_tool:
            raise ValueError("expected_args needs an expected_tool")
        return self


class LineError(Contract):
    """One invalid line of a JSONL file (1-based line number)."""

    line: int
    message: str


def parse_lines(text: str) -> tuple[list[TestItem], list[LineError]]:
    """Parse JSONL text, skipping blank lines; report every invalid line and duplicate id."""
    items: list[TestItem] = []
    errors: list[LineError] = []
    seen: dict[str, int] = {}
    for n, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            item = TestItem.model_validate_json(raw)
        except ValidationError as exc:
            msg = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'item'}: {e['msg']}" for e in exc.errors()
            )
            errors.append(LineError(line=n, message=msg))
            continue
        if item.id in seen:
            msg = f"duplicate id {item.id!r} (first on line {seen[item.id]})"
            errors.append(LineError(line=n, message=msg))
            continue
        seen[item.id] = n
        items.append(item)
    return items, errors


def load_items(path: str | Path) -> list[TestItem]:
    """Load a JSONL test set. Raises ValueError listing every invalid line."""
    items, errors = parse_lines(Path(path).read_text(encoding="utf-8"))
    if errors:
        detail = "\n".join(f"line {e.line}: {e.message}" for e in errors)
        raise ValueError(f"{path}: {len(errors)} invalid line(s)\n{detail}")
    return items
