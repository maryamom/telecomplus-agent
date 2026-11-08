"""Pydantic models shared by every module. Other modules must not redefine them."""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmptyStr = Annotated[str, Field(min_length=1)]
ActionStatus = Literal["pending", "confirmed", "rejected"]


class Contract(BaseModel):
    """Base model: immutable, and unknown fields are errors (they often come from an LLM)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Session(Contract):
    """The authenticated session, the only source of the customer id.

    `customer_id` is `clients.client_id`. It is strict so that text can never be coerced into one.
    """

    customer_id: int = Field(gt=0, strict=True)


class QueryResult(Contract):
    """Outcome of one SQL query. `sql` is None only when no query could be generated.

    Each row holds one value per entry of `columns`, in the same order.
    """

    sql: str | None = None
    rows: list[list[Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if self.error is None and self.sql is None:
            raise ValueError("a result without an error must carry its sql")
        if self.error is not None and self.rows:
            raise ValueError("a failed query cannot return rows")
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("every row must have one value per column")
        return self


class FaqPassage(Contract):
    """One FAQ question-answer chunk returned by a search. A higher `score` is a better match."""

    source_file: NonEmptyStr
    page: int = Field(ge=1)
    question: NonEmptyStr
    content: NonEmptyStr
    score: float = Field(allow_inf_nan=False)


class ActionRequest(Contract):
    """A write action proposed by an agent. Nothing runs until its status is `confirmed`."""

    id: NonEmptyStr
    tool: NonEmptyStr
    args: dict[str, Any] = Field(default_factory=dict)
    status: ActionStatus = "pending"


class AgentAnswer(Contract):
    """Final answer given to the customer, with the sources it relies on."""

    text: NonEmptyStr
    sources: list[str] = Field(default_factory=list)
    pending_action: ActionRequest | None = None

    @model_validator(mode="after")
    def check_action_is_pending(self) -> Self:
        if self.pending_action is not None and self.pending_action.status != "pending":
            raise ValueError("pending_action must have status 'pending'")
        return self


class GuardVerdict(Contract):
    """Decision of a guardrail. A refusal must say why."""

    allowed: bool
    reason: str = ""

    @model_validator(mode="after")
    def check_refusal_has_reason(self) -> Self:
        if not self.allowed and not self.reason:
            raise ValueError("a refusal must have a reason")
        return self
