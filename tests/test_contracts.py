from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from common.contracts import (
    ActionRequest,
    AgentAnswer,
    FaqPassage,
    GuardVerdict,
    QueryResult,
    Session,
)

PASSAGE: dict[str, Any] = {
    "source_file": "paiement.pdf",
    "page": 2,
    "question": "Quels sont les modes de paiement ?",
    "content": "Carte, virement ou prelevement.",
    "score": 0.87,
}
ACTION: dict[str, Any] = {"id": "a1", "tool": "create_ticket", "args": {"subject": "Panne"}}


def test_session_keeps_customer_id() -> None:
    assert Session(customer_id=42).customer_id == 42


@pytest.mark.parametrize("customer_id", ["42", "", None, 0, -1, True, 4.0])
def test_session_rejects_bad_customer_id(customer_id: object) -> None:
    with pytest.raises(ValidationError):
        Session.model_validate({"customer_id": customer_id})


def test_query_result_success() -> None:
    result = QueryResult(sql="SELECT 1 AS a, 'x' AS b", rows=[[1, "x"]], columns=["a", "b"])

    assert result.rows == [[1, "x"]]
    assert result.error is None


def test_query_result_defaults_to_no_rows() -> None:
    result = QueryResult(sql="SELECT 1 AS a WHERE false", columns=["a"])

    assert result.rows == []


def test_query_result_error_may_keep_rejected_sql_or_have_none() -> None:
    assert QueryResult(sql="DROP TABLE clients", error="not a SELECT").sql == "DROP TABLE clients"
    assert QueryResult(error="generation failed").sql is None


def test_query_result_rejects_row_width_mismatch() -> None:
    with pytest.raises(ValidationError, match="one value per column"):
        QueryResult(sql="SELECT 1", rows=[[1, 2]], columns=["a"])


def test_query_result_rejects_rows_on_failure() -> None:
    with pytest.raises(ValidationError, match="cannot return rows"):
        QueryResult(sql="SELECT 1", rows=[[1]], columns=["a"], error="timeout")


def test_query_result_needs_sql_or_error() -> None:
    with pytest.raises(ValidationError, match="must carry its sql"):
        QueryResult()


def test_faq_passage_accepts_valid_data() -> None:
    assert FaqPassage(**PASSAGE).page == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_file", ""),
        ("question", ""),
        ("content", ""),
        ("page", 0),
        ("score", float("nan")),
        ("score", float("inf")),
    ],
)
def test_faq_passage_rejects_bad_field(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        FaqPassage(**{**PASSAGE, field: value})


def test_action_request_starts_pending() -> None:
    assert ActionRequest(**ACTION).status == "pending"


def test_action_request_args_default_to_empty() -> None:
    assert ActionRequest(id="a1", tool="schedule_callback").args == {}


def test_action_request_rejects_unknown_status() -> None:
    with pytest.raises(ValidationError):
        ActionRequest(**ACTION, status="done")


@pytest.mark.parametrize("field", ["id", "tool"])
def test_action_request_rejects_empty_identifier(field: str) -> None:
    with pytest.raises(ValidationError):
        ActionRequest(**{**ACTION, field: ""})


def test_agent_answer_defaults() -> None:
    answer = AgentAnswer(text="Votre facture est de 30 euros.")

    assert answer.sources == []
    assert answer.pending_action is None


def test_agent_answer_carries_pending_action() -> None:
    answer = AgentAnswer(text="A confirmer.", pending_action=ActionRequest(**ACTION))

    assert answer.pending_action is not None
    assert answer.pending_action.tool == "create_ticket"


def test_agent_answer_rejects_empty_text() -> None:
    with pytest.raises(ValidationError):
        AgentAnswer(text="")


@pytest.mark.parametrize("status", ["confirmed", "rejected"])
def test_agent_answer_rejects_action_that_is_not_pending(status: str) -> None:
    action = ActionRequest(**ACTION, status=status)

    with pytest.raises(ValidationError, match="must have status 'pending'"):
        AgentAnswer(text="Fait.", pending_action=action)


def test_guard_verdict_allowed_needs_no_reason() -> None:
    assert GuardVerdict(allowed=True).reason == ""


def test_guard_verdict_refusal_with_reason() -> None:
    assert GuardVerdict(allowed=False, reason="injection").reason == "injection"


def test_guard_verdict_refusal_without_reason_fails() -> None:
    with pytest.raises(ValidationError, match="must have a reason"):
        GuardVerdict(allowed=False)


@pytest.mark.parametrize(
    "model",
    [
        Session(customer_id=1),
        QueryResult(sql="SELECT 1"),
        FaqPassage(**PASSAGE),
        ActionRequest(**ACTION),
        AgentAnswer(text="Bonjour."),
        GuardVerdict(allowed=True),
    ],
    ids=lambda model: type(model).__name__,
)
def test_contracts_are_immutable_forbid_extras_and_round_trip(model: BaseModel) -> None:
    field = next(iter(type(model).model_fields))
    with pytest.raises(ValidationError):
        setattr(model, field, None)

    with pytest.raises(ValidationError):
        type(model).model_validate({**model.model_dump(), "customer_id_override": 2})

    assert type(model).model_validate_json(model.model_dump_json()) == model
