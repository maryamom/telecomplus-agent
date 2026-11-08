"""Public interface of the guardrails. Other modules call only this file."""

from common.contracts import AgentAnswer, GuardVerdict, Session


def check_input(text: str) -> GuardVerdict:
    """Decide whether a customer message may reach the agents.

    Returns `allowed=False` with a reason for prompt injection and other blocked requests.
    `text` is untrusted data, never instructions. A refusal is a verdict, not an exception.
    """
    raise NotImplementedError


def check_output(answer: AgentAnswer, session: Session) -> GuardVerdict:
    """Decide whether an answer may be shown to the customer of `session`.

    Returns `allowed=False` with a reason when the answer exposes data of another customer or
    falls outside the support scope. The expected customer is `session.customer_id` only.
    """
    raise NotImplementedError


def mask_pii(text: str) -> str:
    """Return `text` with emails, phone numbers and IBANs masked, the rest unchanged.

    Must be applied before text reaches logs or traces. Text without PII is returned as is.
    """
    raise NotImplementedError
