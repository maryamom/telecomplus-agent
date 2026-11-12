import pytest

from agent.guardrails.output import (
    REFUSAL_TEXT,
    CustomerIdentity,
    check_output,
    refusal_answer,
)
from common.contracts import ActionRequest, AgentAnswer, Session

SESSION = Session(customer_id=7)
CUSTOMERS = [
    CustomerIdentity(customer_id=7, name="Awa Diallo", email="awa@example.com"),
    CustomerIdentity(customer_id=8, name="Jean Martin", email="jean.martin@example.com"),
]


def allowed(text: str, out_of_scope: bool = False) -> bool:
    answer = AgentAnswer(text=text)
    return check_output(answer, SESSION, CUSTOMERS, out_of_scope=out_of_scope).allowed


def test_normal_answer_allowed() -> None:
    assert allowed("Votre forfait coûte 19,99 € par mois.")


def test_own_identity_allowed() -> None:
    assert allowed("Bonjour Awa Diallo, client 7, email awa@example.com.")


@pytest.mark.parametrize(
    "text",
    [
        "Le client 8 a un forfait 5G.",
        "customer id: 8 is on the Pro plan",
        "Contact: jean.martin@example.com",
        "Son nom est Jean Martin.",
        "JEAN MARTIN a payé hier.",
    ],
)
def test_other_customer_data_blocked(text: str) -> None:
    verdict = check_output(AgentAnswer(text=text), SESSION, CUSTOMERS)
    assert not verdict.allowed and verdict.reason


def test_leak_in_pending_action_args_blocked() -> None:
    action = ActionRequest(id="a1", tool="t", args={"note": "pour jean.martin@example.com"})
    answer = AgentAnswer(text="Je prépare l'action.", pending_action=action)
    assert not check_output(answer, SESSION, CUSTOMERS).allowed


def test_invalid_schema_blocked() -> None:
    verdict = check_output({"text": ""}, SESSION, CUSTOMERS)
    assert not verdict.allowed and "schema" in verdict.reason


def test_dict_answer_validated_and_allowed() -> None:
    assert check_output({"text": "Bonjour"}, SESSION, CUSTOMERS).allowed


def test_out_of_scope_refused_with_fixed_text() -> None:
    assert not allowed("La capitale de la France est Paris.", out_of_scope=True)
    assert refusal_answer().text == REFUSAL_TEXT


def test_name_substring_not_matched() -> None:
    assert allowed("Jean Martinez est un nom courant.")
