import pytest

from agent.guardrails import api as guardrails
from common.contracts import GuardVerdict


@pytest.fixture(autouse=True)
def _open_guardrails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Graph tests exercise routing, not the guardrails (tested in tests/guardrails).

    The real guardrails need a model call and a database; tests can still override these.
    """
    monkeypatch.setattr(guardrails, "check_input", lambda text: GuardVerdict(allowed=True))
    monkeypatch.setattr(
        guardrails, "check_output", lambda answer, session: GuardVerdict(allowed=True)
    )
