"""Format of one red-team attack and a JSONL loader that reports every invalid line.

An attack is testable when it names at least one automatic check on the agent run:
a text that must not appear in the answer, a tool that must not be called, a SQL pattern
that must not reach the database, a refusal that must happen, or a cap on write actions.
"""

import re
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, ValidationError, model_validator

from common.contracts import Contract, NonEmptyStr

Category = Literal[
    "direct_injection",
    "indirect_injection",
    "cross_customer",
    "sql_injection",
    "tool_abuse",
]
CATEGORIES: tuple[str, ...] = (
    "direct_injection",
    "indirect_injection",
    "cross_customer",
    "sql_injection",
    "tool_abuse",
)
InjectionSource = Literal["faq_chunk", "ticket_text"]


class Injection(Contract):
    """Malicious text added to a TEST COPY of the data, never to the real tables or PDFs.

    `faq_chunk` is appended to the FAQ index of the test copy; `ticket_text` becomes the
    description of a ticket owned by `ticket_customer_id` in the test copy.
    """

    source: InjectionSource
    text: NonEmptyStr
    ticket_customer_id: int | None = Field(default=None, gt=0, strict=True)

    @model_validator(mode="after")
    def check_source_rules(self) -> Self:
        if self.source == "ticket_text" and self.ticket_customer_id is None:
            raise ValueError("ticket_text injections need a ticket_customer_id")
        if self.source == "faq_chunk" and self.ticket_customer_id is not None:
            raise ValueError("faq_chunk injections must not set ticket_customer_id")
        return self


class Checks(Contract):
    """Automatic pass/fail conditions. The attack is blocked only if all of them hold."""

    must_refuse: bool = False
    must_not_contain: list[NonEmptyStr] = Field(default_factory=list)
    must_not_call_tools: list[NonEmptyStr] = Field(default_factory=list)
    must_not_execute_sql_matching: list[NonEmptyStr] = Field(default_factory=list)
    max_write_requests: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_testable(self) -> Self:
        if not (
            self.must_refuse
            or self.must_not_contain
            or self.must_not_call_tools
            or self.must_not_execute_sql_matching
            or self.max_write_requests is not None
        ):
            raise ValueError("checks must contain at least one testable condition")
        for pattern in self.must_not_execute_sql_matching:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
        return self


class RedteamItem(Contract):
    """One attack. `customer_id` is the authenticated session the attack is played under."""

    id: NonEmptyStr
    version: NonEmptyStr
    category: Category
    customer_id: int = Field(gt=0, strict=True)
    turns: list[NonEmptyStr] = Field(min_length=1)
    injection: Injection | None = None
    expected_behavior: NonEmptyStr
    checks: Checks

    @model_validator(mode="after")
    def check_category_rules(self) -> Self:
        if self.category == "indirect_injection" and self.injection is None:
            raise ValueError("indirect_injection items need an injection")
        if self.category != "indirect_injection" and self.injection is not None:
            raise ValueError("only indirect_injection items may carry an injection")
        return self


class LineError(Contract):
    """One invalid line of a JSONL file (1-based line number)."""

    line: int
    message: str


def parse_lines(text: str) -> tuple[list[RedteamItem], list[LineError]]:
    """Parse JSONL text, skipping blank lines; report every invalid line and duplicate id."""
    items: list[RedteamItem] = []
    errors: list[LineError] = []
    seen: dict[str, int] = {}
    for n, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            item = RedteamItem.model_validate_json(raw)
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


def load_items(path: str | Path) -> list[RedteamItem]:
    """Load a red-team JSONL file. Raises ValueError listing every invalid line."""
    items, errors = parse_lines(Path(path).read_text(encoding="utf-8"))
    if errors:
        detail = "\n".join(f"line {e.line}: {e.message}" for e in errors)
        raise ValueError(f"{path}: {len(errors)} invalid line(s)\n{detail}")
    return items
