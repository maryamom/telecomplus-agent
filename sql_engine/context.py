"""Context file of one database: schema catalog, glossary, examples and policy.

The context file is the only thing that changes between databases. This module defines its
schema and loads it from YAML.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ContextError(ValueError):
    """The context file is missing, is not valid YAML, or does not match the schema."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColumnContext(_Strict):
    name: str
    type: str
    description: str = ""
    sample_values: list[str] = Field(default_factory=list)
    pii: bool = False


class TableContext(_Strict):
    name: str
    description: str = ""
    columns: list[ColumnContext]

    def column(self, name: str) -> ColumnContext | None:
        return next((c for c in self.columns if c.name == name), None)


class GlossaryEntry(_Strict):
    term: str
    definition: str


class ExampleContext(_Strict):
    question: str
    sql: str


class PolicyContext(_Strict):
    allowed_tables: list[str]
    # table name -> column holding the customer id; restricted to the session customer.
    row_filter: dict[str, str] = Field(default_factory=dict)
    read_only: bool = True
    max_rows: int = Field(default=100, gt=0)


class DatabaseContext(_Strict):
    name: str
    description: str = ""
    tables: list[TableContext]
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    examples: list[ExampleContext] = Field(default_factory=list)
    policy: PolicyContext

    @model_validator(mode="after")
    def _check_policy_refers_to_known_schema(self) -> "DatabaseContext":
        tables = {t.name: t for t in self.tables}
        if len(tables) != len(self.tables):
            raise ValueError("duplicate table name in tables")
        for name in self.policy.allowed_tables:
            if name not in tables:
                raise ValueError(f"policy.allowed_tables: unknown table {name!r}")
        for name, column in self.policy.row_filter.items():
            if name not in self.policy.allowed_tables:
                raise ValueError(f"policy.row_filter: table {name!r} is not allowed")
            if tables[name].column(column) is None:
                raise ValueError(f"policy.row_filter: unknown column {name}.{column}")
        return self

    def table(self, name: str) -> TableContext | None:
        return next((t for t in self.tables if t.name == name), None)


def parse_context(data: Any) -> DatabaseContext:
    """Validate an already-loaded YAML structure."""
    try:
        return DatabaseContext.model_validate(data)
    except ValidationError as exc:
        raise ContextError(str(exc)) from exc


def load_context(path: Path) -> DatabaseContext:
    """Load and validate a context YAML file."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ContextError(f"cannot read context file {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ContextError(f"invalid YAML in {path}: {exc}") from exc
    return parse_context(data)


def dump_context(context: DatabaseContext, path: Path) -> None:
    """Write a context as YAML (used by introspection for the draft file)."""
    Path(path).write_text(
        yaml.safe_dump(context.model_dump(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
