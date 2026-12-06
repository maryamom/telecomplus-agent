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


def obs(
    trace_id: str, start: str, end: str | None, cost: float | None, tags: list[str]
) -> dict[str, Any]:
    return {
        "traceId": trace_id,
        "startTime": start,
        "endTime": end,
        "totalCost": cost,
        "tags": tags,
    }


def test_fetch_traces_rebuilds_traces_from_v2_observations() -> None:
    seen: list[httpx.Request] = []
    pages = {
        None: {
            "data": [
                obs("t1", "2026-12-06T10:00:00Z", "2026-12-06T10:00:01Z", 0.001, ["qtype:faq"]),
                obs("t2", "2026-12-06T11:00:00Z", "2026-12-06T11:00:04Z", 0.004, ["qtype:sql"]),
            ],
            "meta": {"cursor": "c1"},
        },
        "c1": {"data": [], "meta": {"cursor": "c2"}},  # an empty page that still has a cursor
        "c2": {
            "data": [
                obs("t1", "2026-12-06T10:00:01Z", "2026-12-06T10:00:03Z", 0.002, ["qtype:faq"])
            ],
            "meta": {},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=pages[request.url.params.get("cursor")])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    traces = fetch_traces(
        make_settings(), "2026-12-06T00:00:00Z", "2026-12-07T00:00:00Z", client=client
    )
    by_id = {t["id"]: t for t in traces}
    assert by_id["t1"]["latency"] == pytest.approx(3.0)
    assert by_id["t1"]["totalCost"] == pytest.approx(0.003)
    assert by_id["t2"]["tags"] == ["qtype:sql"]
    assert len(seen) == 3
    assert seen[0].url.path == "/api/public/v2/observations"
    assert seen[0].url.params["fromStartTime"] == "2026-12-06T00:00:00Z"
    assert "usage" in seen[0].url.params["fields"].split(",")
    assert seen[0].headers["authorization"].startswith("Basic ")


def test_fetch_traces_keeps_only_the_tag() -> None:
    body = {
        "data": [
            obs("t1", "2026-12-06T10:00:00Z", "2026-12-06T10:00:01Z", 0.001, ["run:1"]),
            obs("t2", "2026-12-06T10:00:00Z", "2026-12-06T10:00:01Z", 0.001, ["run:2"]),
        ],
        "meta": {},
    }
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
    traces = fetch_traces(make_settings(), "2026-12-06", tag="run:1", client=client)
    assert [t["id"] for t in traces] == ["t1"]


def test_trace_without_cost_or_valid_time_is_skipped() -> None:
    from scripts.cost_latency import trace_from_observations

    rebuilt = trace_from_observations([obs("t", "not-a-date", None, None, [])])
    assert rebuilt["totalCost"] is None and rebuilt["latency"] is None
    report = build_report([rebuilt, trace(1.0, 0.01)])
    assert report["n_skipped"] == 1 and report["n_requests"] == 1


def test_fetch_traces_without_keys_fails() -> None:
    empty = Settings(langfuse_public_key="", langfuse_secret_key="")
    with pytest.raises(RuntimeError):
        fetch_traces(empty, "2026-11-12")


def test_fetch_traces_http_error() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(httpx.HTTPStatusError):
        fetch_traces(make_settings(), "2026-11-12", client=client)


def test_main_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {**obs("t1", "2026-12-06T10:00:00Z", "2026-12-06T10:00:01Z", 0.01, []), "name": "llm.sql"}
    ]
    monkeypatch.setattr(cost_latency, "fetch_observations", lambda *a, **k: rows)
    out = tmp_path / "cost_latency.json"
    assert cost_latency.main(["--from", "2026-11-12", "--output", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["p95_ms"] == pytest.approx(1000)
    assert data["cost_per_request_usd"] == pytest.approx(0.01)
    assert data["by_step"]["llm.sql"] == {"n": 1, "p50_ms": 1000.0, "p95_ms": 1000.0}


def test_main_reports_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cost_latency, "fetch_observations", lambda *a, **k: [])
    out = tmp_path / "x.json"
    assert cost_latency.main(["--from", "2026-11-12", "--output", str(out)]) == 1
    assert not out.exists()


def test_step_latencies_by_name() -> None:
    from scripts.cost_latency import step_latencies

    rows = [
        {
            "name": "llm.router",
            "startTime": "2026-12-06T10:00:00Z",
            "endTime": "2026-12-06T10:00:01Z",
        },
        {
            "name": "llm.router",
            "startTime": "2026-12-06T10:00:00Z",
            "endTime": "2026-12-06T10:00:03Z",
        },
        {"name": "llm.sql", "startTime": "2026-12-06T10:00:00Z", "endTime": None},
        {"name": "llm.sql", "startTime": "2026-12-06T10:00:05Z", "endTime": "2026-12-06T10:00:04Z"},
    ]
    steps = step_latencies(rows)
    assert steps == {"llm.router": {"n": 2, "p50_ms": 2000.0, "p95_ms": pytest.approx(2900.0)}}
