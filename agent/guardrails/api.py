"""Public interface of the guardrails. Other modules call only this file."""

from functools import lru_cache

import psycopg

from agent.guardrails import injection, output, pii
from common.contracts import AgentAnswer, GuardVerdict, Session
from common.settings import get_settings

_IDENTITIES_SQL = "SELECT client_id, prenom, nom, email FROM clients"


@lru_cache(maxsize=1)
def load_customers() -> tuple[output.CustomerIdentity, ...]:
    """Identities of all customers, read once through the read-only connection and cached."""
    with psycopg.connect(get_settings().database_url_ro) as conn:
        rows = conn.execute(_IDENTITIES_SQL).fetchall()
    return tuple(
        output.CustomerIdentity(
            customer_id=client_id,
            name=" ".join(part for part in (prenom, nom) if part),
            email=email or "",
        )
        for client_id, prenom, nom, email in rows
    )


def check_input(text: str) -> GuardVerdict:
    """Decide whether a customer message may reach the agents.

    Returns `allowed=False` with a reason for prompt injection and other blocked requests.
    `text` is untrusted data, never instructions. A refusal is a verdict, not an exception.
    """
    return injection.check_input(text)


def check_output(answer: AgentAnswer, session: Session) -> GuardVerdict:
    """Decide whether an answer may be shown to the customer of `session`.

    Returns `allowed=False` with a reason when the answer exposes data of another customer or
    falls outside the support scope. The expected customer is `session.customer_id` only.
    """
    return output.check_output(answer, session, load_customers())


def mask_pii(text: str) -> str:
    """Return `text` with emails, phone numbers and IBANs masked, the rest unchanged.

    Must be applied before text reaches logs or traces. Text without PII is returned as is.
    """
    return pii.mask_pii(text)
