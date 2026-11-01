from collections.abc import Callable
from pathlib import Path
from typing import Any, get_type_hints

import pytest

from agent.guardrails.api import check_input, check_output, mask_pii
from common.contracts import AgentAnswer, GuardVerdict, QueryResult, Session
from sql_engine.api import answer_query

SESSION = Session(customer_id=1)
ANSWER = AgentAnswer(text="Bonjour")


@pytest.mark.parametrize(
    ("stub", "args"),
    [
        (answer_query, ("Ma facture ?", SESSION, Path("context/telecomplus.yaml"))),
        (check_input, ("Bonjour",)),
        (check_output, (ANSWER, SESSION)),
        (mask_pii, ("Bonjour",)),
    ],
)
def test_stub_raises_not_implemented(stub: Callable[..., Any], args: tuple[Any, ...]) -> None:
    with pytest.raises(NotImplementedError):
        stub(*args)


@pytest.mark.parametrize(
    ("stub", "hints"),
    [
        (
            answer_query,
            {
                "question": str,
                "session": Session,
                "context_path": Path,
                "return": QueryResult,
            },
        ),
        (check_input, {"text": str, "return": GuardVerdict}),
        (check_output, {"answer": AgentAnswer, "session": Session, "return": GuardVerdict}),
        (mask_pii, {"text": str, "return": str}),
    ],
)
def test_stub_signature_matches_contract(stub: Callable[..., Any], hints: dict[str, type]) -> None:
    assert get_type_hints(stub) == hints


@pytest.mark.parametrize("stub", [answer_query, check_input, check_output, mask_pii])
def test_stub_documents_its_contract(stub: Callable[..., Any]) -> None:
    assert stub.__doc__


def test_answer_query_requires_a_session() -> None:
    with pytest.raises(TypeError):
        answer_query("Ma facture ?", context_path=Path("x.yaml"))  # type: ignore[call-arg]
