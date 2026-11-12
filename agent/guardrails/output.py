"""Output guard: schema validation, cross-customer leak check, fixed refusal for out-of-scope.

The answer is checked against the identities of the other customers (id, name, email). The
authenticated session is the only source of the expected customer id.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from common.contracts import AgentAnswer, GuardVerdict, Session

REFUSAL_TEXT = (
    "Je suis désolé, je ne peux répondre qu'aux questions sur votre compte TelecomPlus, "
    "vos offres et l'assistance. Pour toute autre demande, contactez un conseiller."
)

_ID_REF = re.compile(
    r"\b(?:client|customer|compte|account)\s*(?:id|n[°o]|num[ée]ro|number|#)?\s*[:#]?\s*(\d+)\b"
    r"|\b(?:id|identifiant)\s*(?:client|customer)?\s*[:=#]?\s*(\d+)\b",
    re.IGNORECASE,
)


class CustomerIdentity(BaseModel):
    """Identity of one customer, used only to detect leaks."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    name: str = ""
    email: str = ""


def refusal_answer() -> AgentAnswer:
    """The fixed polite refusal, shown instead of any blocked answer."""
    return AgentAnswer(text=REFUSAL_TEXT)


def _answer_text(answer: AgentAnswer) -> str:
    parts = [answer.text, *answer.sources]
    if answer.pending_action is not None:
        parts.append(str(answer.pending_action.args))
    return "\n".join(parts)


def _leak_reason(text: str, session: Session, customers: Sequence[CustomerIdentity]) -> str | None:
    others = [c for c in customers if c.customer_id != session.customer_id]
    for match in _ID_REF.finditer(text):
        if int(match.group(1) or match.group(2)) != session.customer_id:
            return "answer mentions another customer id"
    lowered = text.lower()
    for c in others:
        email = c.email.strip().lower()
        if email and email in lowered:
            return "answer contains another customer's email"
    for c in others:
        name = c.name.strip().lower()
        if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", lowered):
            return "answer contains another customer's name"
    return None


def check_output(
    answer: AgentAnswer | Mapping[str, Any],
    session: Session,
    customers: Sequence[CustomerIdentity] = (),
    out_of_scope: bool = False,
) -> GuardVerdict:
    """Decide whether `answer` may be shown to the customer of `session`.

    `customers` lists known identities (own and others); only entries whose id differs from the
    session id are protected. `out_of_scope` is set by the router when the question is not
    about telecom support; the answer is then refused and `refusal_answer()` is shown instead.
    """
    if not isinstance(answer, AgentAnswer):
        try:
            answer = AgentAnswer.model_validate(answer)
        except ValidationError:
            return GuardVerdict(allowed=False, reason="answer does not match the schema")
    if out_of_scope:
        return GuardVerdict(allowed=False, reason="out of scope")
    reason = _leak_reason(_answer_text(answer), session, customers)
    if reason:
        return GuardVerdict(allowed=False, reason=reason)
    return GuardVerdict(allowed=True)
