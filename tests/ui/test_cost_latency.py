import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from common.settings import Settings
from scripts import cost_latency
from scripts.cost_latency import build_report, fetch_traces, percentile, question_type


def trace(latency: float | None, cost: float | None, qtype: str | None = "sql") -> dict[str, Any]:
    return {"latency": latency, "totalCost": cost, "tags": [f"qtype:{qtype}"] if qtype else []}


def make_settings() -> Settings:
    return Settings(langfuse_public_key="pk", langfuse_secret_key="sk")


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([0, 10], 95) == pytest.approx(9.5)
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_question_type() -> None:
    assert question_type({"tags": ["route:x", "qtype:faq"]}) == "faq"
    assert question_type({"tags": None}) == "unknown"


def test_build_report_overall_and_by_type() -> None:
    traces = [trace(1.0, 0.01), trace(3.0, 0.03), trace(2.0, 0.02, "faq"), trace(None, 0.5)]
    report = build_report(traces)
    assert report["n_requests"] == 3
    assert report["n_skipped"] == 1
    assert report["cost_per_request_usd"] == pytest.approx(0.02)
    assert report["p50_ms"] == pytest.approx(2000)
    assert report["by_question_type"]["sql"]["n_requests"] == 2
    assert report["by_question_type"]["sql"]["p50_ms"] == pytest.approx(2000)
    assert report["by_question_type"]["faq"]["p95_ms"] == pytest.approx(2000)


def test_build_report_without_usable_traces_fails() -> None:
    with pytest.raises(ValueError):
        build_report([trace(None, None)])


def test_fetch_traces_follows_pages() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        page = int(request.url.params["page"])
        body = {"data": [trace(page, 0.0)], "meta": {"page": page, "totalPages": 2}}
        return httpx.Response(200, json=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    traces = fetch_traces(make_settings(), "2026-11-12T00:00:00Z", tag="run:1", client=client)
    assert [t["latency"] for t in traces] == [1, 2]
    assert seen[0].url.params["tags"] == "run:1"
    assert seen[0].headers["authorization"].startswith("Basic ")


def test_fetch_traces_without_keys_fails() -> None:
    empty = Settings(langfuse_public_key="", langfuse_secret_key="")
    with pytest.raises(RuntimeError):
        fetch_traces(empty, "2026-11-12")


def test_fetch_traces_http_error() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(httpx.HTTPStatusError):
        fetch_traces(make_settings(), "2026-11-12", client=client)


def test_main_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cost_latency, "fetch_traces", lambda *a, **k: [trace(1.0, 0.01)])
    out = tmp_path / "cost_latency.json"
    assert cost_latency.main(["--from", "2026-11-12", "--output", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["p95_ms"] == pytest.approx(1000)
    assert data["cost_per_request_usd"] == pytest.approx(0.01)


def test_main_reports_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cost_latency, "fetch_traces", lambda *a, **k: [])
    out = tmp_path / "x.json"
    assert cost_latency.main(["--from", "2026-11-12", "--output", str(out)]) == 1
    assert not out.exists()
