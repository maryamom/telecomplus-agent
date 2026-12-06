import json
from pathlib import Path

import pytest

from common.settings import Settings
from scripts import scan_traces as st


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("contact: david.fournier@email.com", "email"),
        ("tel 06 98 24 64 92", "phone"),
        ("tel 0698246492", "phone"),
        ("+33 6 98 24 64 92", "phone"),
        ("IBAN FR76 3000 6000 0112 3456 7890 189", "iban"),
    ],
)
def test_personal_data_is_found(text: str, kind: str) -> None:
    assert st.find_pii(text)[kind] == 1


@pytest.mark.parametrize(
    "text",
    [
        "[EMAIL] [PHONE] [IBAN]",  # masked by agent/guardrails/pii.py
        '{"startTime": 1765012345678, "latency": 0.000231}',  # long numbers, small decimals
        '{"id": "7f3a9c2e-1b4d-4e8f-9a6b-0c1d2e3f4a5b", "model": "openai/gpt-6-luna"}',
        "facture de 34,99 € le 2025-11-01",
    ],
)
def test_masked_tags_and_ordinary_values_are_not_flagged(text: str) -> None:
    assert not st.find_pii(text)


def test_scan_reports_ids_and_counts_never_values() -> None:
    observations = [
        {"id": "o1", "traceId": "t1", "input": "my mail is a@b.fr"},
        {"id": "o2", "traceId": "t1", "metadata": {"role": "router", "cost": 0.0002}},
        {"id": "o3", "traceId": "t2", "output": "call 0611223344"},
    ]
    report = st.build_report(observations, {"from": "x"})
    assert report["traces_scanned"] == 2 and report["observations_scanned"] == 3
    assert report["matches"] == {"email": 1, "phone": 1, "iban": 0}
    assert report["trace_ids"] == ["t1", "t2"] and report["observation_ids"] == ["o1", "o3"]
    assert "a@b.fr" not in str(report) and "0611223344" not in str(report)


def test_main_without_observations_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(st, "fetch_observations", lambda *a, **k: [])
    out = tmp_path / "pii.json"
    assert st.main(["--from", "2026-12-06T00:00:00Z", "--output", str(out)]) == 1
    assert not out.exists()


def test_main_asks_for_inputs_and_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []

    def fake(
        settings: Settings, start: str, end: str | None, fields: tuple[str, ...]
    ) -> list[dict[str, str]]:
        calls.append(fields)
        return [{"id": "o1", "traceId": "t1", "output": "[EMAIL]"}]

    monkeypatch.setattr(st, "fetch_observations", fake)
    out = tmp_path / "pii.json"
    assert st.main(["--from", "2026-12-06T00:00:00Z", "--output", str(out)]) == 0
    assert "io" in calls[0]
    assert json.loads(out.read_text())["objects_with_pii"] == 0
