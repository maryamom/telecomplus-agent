import httpx
import pytest

from common.settings import Settings
from scripts import langfuse_api as lf


def settings() -> Settings:
    return Settings(_env_file=None, langfuse_public_key="pk", langfuse_secret_key="sk")


def test_cursor_pagination_until_no_cursor() -> None:
    cursors: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cursor = request.url.params.get("cursor")
        cursors.append(cursor)
        if cursor is None:
            return httpx.Response(200, json={"data": [{"id": "a"}], "meta": {"cursor": "next"}})
        return httpx.Response(200, json={"data": [{"id": "b"}], "meta": {"cursor": None}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    out = lf.fetch_observations(settings(), "2026-12-06T00:00:00Z", None, ("core", "io"), client)
    assert [o["id"] for o in out] == ["a", "b"] and cursors == [None, "next"]


def test_both_bounds_and_fields_are_sent() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": [], "meta": {}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    lf.fetch_observations(settings(), "2026-12-06T00:00:00Z", None, ("core", "usage"), client)
    params = seen[0].url.params
    assert params["toStartTime"].endswith("Z") and params["fields"] == "core,usage"
    assert int(params["limit"]) == lf.PAGE_SIZE


def test_gone_endpoint_raises() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(410)))
    with pytest.raises(httpx.HTTPStatusError):
        lf.fetch_observations(settings(), "2026-12-06", None, ("core",), client)


def test_missing_keys_raise() -> None:
    with pytest.raises(RuntimeError):
        lf.fetch_observations(Settings(_env_file=None), "2026-12-06", None, ("core",))


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("2026-12-06T10:00:00Z", True),
        ("2026-12-06T10:00:00.123+00:00", True),
        ("bad", False),
        (None, False),
    ],
)
def test_parse_time(value: object, ok: bool) -> None:
    assert (lf.parse_time(value) is not None) is ok


def test_group_by_trace() -> None:
    groups = lf.group_by_trace([{"traceId": "t1"}, {"traceId": "t2"}, {"traceId": "t1"}])
    assert {k: len(v) for k, v in groups.items()} == {"t1": 2, "t2": 1}
