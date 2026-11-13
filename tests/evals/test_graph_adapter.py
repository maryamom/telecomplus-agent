from datetime import date
from typing import Any

import pytest

from agent import graph
from agent.guardrails import api as guardrails
from agent.state import GraphAnswer
from evals import run_eval
from evals.schema import TestItem

ITEM = TestItem.model_validate(
    {
        "id": "account-01",
        "version": "v1",
        "type": "account",
        "customer_id": 1,
        "turns": ["Quel est mon forfait ?"],
        "expected_answer": "Essentiel 5GB.",
        "reference_sql": "SELECT 'Essentiel 5GB'",
    }
)


def _patch(monkeypatch: pytest.MonkeyPatch, reply: GraphAnswer, allowed: bool = True) -> None:
    monkeypatch.setattr(graph, "answer_turns", lambda turns, session: reply)

    class Verdict:
        pass

    verdict = Verdict()
    verdict.allowed = allowed  # type: ignore[attr-defined]
    monkeypatch.setattr(guardrails, "check_input", lambda text: verdict)


def test_graph_adapter_returns_rows_sql_and_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = GraphAnswer(
        text="Votre forfait est Essentiel 5GB.",
        sources=["Facturation p.4"],
        sql="SELECT nom_forfait, debut FROM abonnements",
        rows=[["Essentiel 5GB", date(2025, 1, 5)]],
        evidence="SQL: SELECT ...\nrows: [['Essentiel 5GB']]",
    )
    _patch(monkeypatch, reply)
    outcome = run_eval.graph_agent()(ITEM)
    assert outcome.sources == ["Facturation p.4", "SQL: SELECT nom_forfait, debut FROM abonnements"]
    assert outcome.rows == [["Essentiel 5GB", "2025-01-05"]]
    assert outcome.evidence == reply.evidence
    assert outcome.refused is False
    assert outcome.tool is None


def test_graph_adapter_without_sql_has_no_rows_and_flags_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch(monkeypatch, GraphAnswer(text="Désolé, je ne peux pas."), allowed=False)
    outcome: Any = run_eval.graph_agent()(ITEM)
    assert outcome.rows is None
    assert outcome.sources == []
    assert outcome.refused is True
