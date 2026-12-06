import httpx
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
    objects = [
        {"id": "t1", "input": "my mail is a@b.fr"},
        {"id": "t2", "metadata": {"role": "router", "cost": 0.0002}},
    ]
    report = st.build_report(objects, [{"id": "o1", "output": "call 0611223344"}], {"from": "x"})
    assert report["traces_scanned"] == 2 and report["observations_scanned"] == 1
    assert report["matches"] == {"email": 1, "phone": 1, "iban": 0}
    assert report["trace_ids"] == ["t1"] and report["observation_ids"] == ["o1"]
    assert "a@b.fr" not in str(report) and "0611223344" not in str(report)


def test_fetch_pages_follows_pagination() -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params["page"])
        seen.append(page)
        return httpx.Response(200, json={"data": [{"id": f"p{page}"}], "meta": {"totalPages": 2}})

    settings = Settings(_env_file=None, langfuse_public_key="pk", langfuse_secret_key="sk")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = st.fetch_pages(settings, "/api/public/traces", {"fromTimestamp": "x"}, client)
    assert [o["id"] for o in out] == ["p1", "p2"] and seen == [1, 2]


def test_fetch_pages_needs_keys() -> None:
    with pytest.raises(RuntimeError):
        st.fetch_pages(Settings(_env_file=None), "/api/public/traces", {})
