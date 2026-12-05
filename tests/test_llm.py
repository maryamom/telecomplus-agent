import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import litellm
import pytest
from pydantic import BaseModel, ValidationError

from common import llm
from common.settings import Settings
from tests.conftest import EMBEDDING_DIM, FakeLLM, fake_vector

SYNTH_PROVIDER = llm.provider_of(Settings(_env_file=None).model_synthesizer)

MESSAGES = [{"role": "user", "content": "secret customer question"}]


class Verdict(BaseModel):
    score: int


def rate_limit_error() -> litellm.RateLimitError:
    return litellm.RateLimitError(message="429", llm_provider="mistral", model="mistral/m")


def use_settings(monkeypatch: pytest.MonkeyPatch, **values: Any) -> None:
    settings = Settings(_env_file=None, **values)
    monkeypatch.setattr(llm, "get_settings", lambda: settings)


class FakeGeneration:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class FakeLangfuse:
    def __init__(self) -> None:
        self.generation = FakeGeneration()
        self.opened: list[dict[str, Any]] = []

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Iterator[FakeGeneration]:
        self.opened.append(kwargs)
        yield self.generation


@pytest.fixture
def langfuse(monkeypatch: pytest.MonkeyPatch, fake_llm: FakeLLM) -> FakeLangfuse:
    client = FakeLangfuse()
    monkeypatch.setattr(llm, "_langfuse", lambda *_: client)
    return client


def test_import_neither_loads_env_file_nor_fetches_price_map() -> None:
    assert os.environ["LITELLM_MODE"] == "PRODUCTION"
    assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


def test_complete_returns_text_and_uses_the_role_model(fake_llm: FakeLLM) -> None:
    fake_llm.script("bonjour")

    assert llm.complete("router", MESSAGES) == "bonjour"
    assert fake_llm.calls[0]["model"] == "mistral/mistral-small-latest"
    assert fake_llm.calls[0]["messages"] == MESSAGES
    assert "response_format" not in fake_llm.calls[0]


def test_complete_turns_off_library_retries(fake_llm: FakeLLM) -> None:
    fake_llm.script("ok")

    llm.complete("router", MESSAGES)

    assert fake_llm.calls[0]["num_retries"] == 0
    assert fake_llm.calls[0]["max_retries"] == 0


@pytest.mark.parametrize(
    ("role", "variable"),
    [
        ("router", "model_router"),
        ("synthesizer", "model_synthesizer"),
        ("judge", "model_judge"),
        ("reviewer", "model_reviewer"),
    ],
)
def test_role_aliases_read_settings(role: llm.ChatRole, variable: str) -> None:
    settings = Settings(_env_file=None)

    assert llm.model_for(role, settings) == getattr(settings, variable)


def test_complete_passes_the_key_of_the_model_provider(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, mistral_api_key="mistral-key", groq_api_key="groq-key")
    fake_llm.script("ok")

    llm.complete("judge", MESSAGES)

    assert fake_llm.calls[0]["api_key"] == "groq-key"


def test_complete_returns_validated_response_model(fake_llm: FakeLLM) -> None:
    fake_llm.script(Verdict(score=2))

    assert llm.complete("judge", MESSAGES, Verdict) == Verdict(score=2)
    assert fake_llm.calls[0]["response_format"] is Verdict


def test_complete_rejects_output_that_breaks_the_response_model(fake_llm: FakeLLM) -> None:
    fake_llm.script('{"score": "not a number"}')

    with pytest.raises(ValidationError):
        llm.complete("judge", MESSAGES, Verdict)


def test_complete_rejects_an_empty_answer(fake_llm: FakeLLM) -> None:
    fake_llm.script("")

    with pytest.raises(llm.LLMResponseError):
        llm.complete("router", MESSAGES)


def test_complete_rejects_unknown_role(fake_llm: FakeLLM) -> None:
    with pytest.raises(ValueError, match="unknown chat role"):
        llm.complete("embedding", MESSAGES)  # type: ignore[call-overload]

    assert fake_llm.calls == []


@pytest.mark.parametrize("role", ["judge", "reviewer"])
def test_grader_sharing_the_synthesizer_provider_is_refused(
    role: llm.ChatRole, fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, **{f"model_{role}": "mistral/mistral-large-latest"})

    with pytest.raises(ValueError, match="another provider"):
        llm.complete(role, MESSAGES)

    assert fake_llm.calls == []


def test_provider_of_handles_nested_model_names() -> None:
    assert llm.provider_of("groq/openai/gpt-oss-120b") == "groq"


@pytest.mark.parametrize("model", ["gpt-4", "cohere/command-r", "anthropic/claude-3"])
def test_provider_of_rejects_unknown_provider(model: str) -> None:
    with pytest.raises(ValueError, match="unknown provider"):
        llm.provider_of(model)


def test_provider_of_accepts_openai() -> None:
    assert llm.provider_of("openai/gpt-6-luna") == "openai"


def test_sql_role_falls_back_to_the_synthesizer_model() -> None:
    settings = Settings(_env_file=None, model_synthesizer="openai/gpt-6-luna", model_sql="")

    assert llm.model_for("sql", settings) == "openai/gpt-6-luna"


def test_sql_role_uses_its_own_model_when_set() -> None:
    settings = Settings(
        _env_file=None,
        model_synthesizer="openai/gpt-6-luna",
        model_sql="mistral/mistral-medium-latest",
    )

    assert llm.model_for("sql", settings) == "mistral/mistral-medium-latest"


def test_calls_use_the_configured_timeout(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, llm_timeout_seconds=5.0, mistral_rpm=1000)
    fake_llm.script("ok")

    llm.complete("router", MESSAGES)
    llm.embed(["a"])

    assert fake_llm.calls[0]["timeout"] == 5.0
    assert fake_llm.embedding_calls[0]["timeout"] == 5.0


def test_timeout_is_not_retried(fake_llm: FakeLLM) -> None:
    fake_llm.script(
        litellm.Timeout(message="slow", model="mistral/m", llm_provider="mistral"), "never reached"
    )

    with pytest.raises(litellm.Timeout):
        llm.complete("router", MESSAGES)

    assert len(fake_llm.calls) == 1


def test_rate_limited_call_is_retried_with_exponential_backoff(fake_llm: FakeLLM) -> None:
    fake_llm.script(rate_limit_error(), rate_limit_error(), rate_limit_error(), "ok")

    assert llm.complete("router", MESSAGES) == "ok"
    assert fake_llm.sleeps == [2.0, 4.0, 8.0]


def test_retries_stop_at_the_configured_limit(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, llm_max_retries=2, mistral_rpm=1000)
    fake_llm.script(*[rate_limit_error() for _ in range(3)], "never reached")

    with pytest.raises(litellm.RateLimitError):
        llm.complete("router", MESSAGES)

    assert len(fake_llm.calls) == 3
    assert fake_llm.sleeps == [2.0, 4.0]


def test_other_errors_are_not_retried(fake_llm: FakeLLM) -> None:
    error = litellm.AuthenticationError(message="401", llm_provider="mistral", model="mistral/m")
    fake_llm.script(error, "never reached")

    with pytest.raises(litellm.AuthenticationError):
        llm.complete("router", MESSAGES)

    assert len(fake_llm.calls) == 1
    assert fake_llm.sleeps == []


def test_each_retry_goes_through_the_rate_limiter(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    acquired: list[tuple[str, int]] = []

    class CountingLimiter:
        def __init__(self, key: tuple[str, int]) -> None:
            self.key = key

        def acquire(self) -> None:
            acquired.append(self.key)

    monkeypatch.setattr(llm, "_limiter", lambda *key: CountingLimiter(key))
    use_settings(monkeypatch, groq_rpm=7)
    fake_llm.script(rate_limit_error(), "ok")

    llm.complete("judge", MESSAGES)

    assert acquired == [("groq", 7), ("groq", 7)]


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_sql",
            "description": "Run a query.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
]


def sql_turn(call_id: str = "call1") -> llm.ToolTurn:
    call = llm.ToolCall(id=call_id, name="run_sql", arguments='{"query": "SELECT 1"}')
    return llm.ToolTurn(tool_calls=[call])


def test_complete_with_tools_returns_tool_calls(fake_llm: FakeLLM) -> None:
    fake_llm.script(sql_turn())

    turn = llm.complete_with_tools("synthesizer", [], TOOLS)

    assert turn.tool_calls == [
        llm.ToolCall(id="call1", name="run_sql", arguments='{"query": "SELECT 1"}')
    ]
    assert fake_llm.calls[0]["tools"] == TOOLS
    assert fake_llm.calls[0]["tool_choice"] == "auto"
    assert fake_llm.calls[0]["model"] == llm.get_settings().model_synthesizer


def test_complete_with_tools_returns_text(fake_llm: FakeLLM) -> None:
    fake_llm.script("bonjour")

    assert llm.complete_with_tools("synthesizer", [], TOOLS).content == "bonjour"


def test_complete_with_tools_rejects_an_empty_turn(fake_llm: FakeLLM) -> None:
    fake_llm.script(llm.ToolTurn())

    with pytest.raises(llm.LLMResponseError):
        llm.complete_with_tools("synthesizer", [], TOOLS)


def test_complete_with_tools_needs_tools(fake_llm: FakeLLM) -> None:
    with pytest.raises(ValueError, match="at least one tool"):
        llm.complete_with_tools("synthesizer", [], [])


def test_complete_with_tools_gives_an_id_to_calls_without_one(fake_llm: FakeLLM) -> None:
    fake_llm.script(sql_turn(call_id=""))

    turn = llm.complete_with_tools("synthesizer", [], TOOLS)

    assert [c.id for c in turn.tool_calls] == ["call_0"]


def test_complete_with_tools_retries_on_rate_limit(fake_llm: FakeLLM) -> None:
    fake_llm.script(rate_limit_error(), rate_limit_error(), sql_turn())

    turn = llm.complete_with_tools("synthesizer", [], TOOLS)

    assert turn.tool_calls[0].name == "run_sql"
    assert fake_llm.sleeps == [2.0, 4.0]


def test_complete_with_tools_gives_up_after_the_retry_limit(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, llm_max_retries=1, **{f"{SYNTH_PROVIDER}_rpm": 1000})
    fake_llm.script(rate_limit_error(), rate_limit_error(), sql_turn())

    with pytest.raises(litellm.RateLimitError):
        llm.complete_with_tools("synthesizer", [], TOOLS)

    assert len(fake_llm.calls) == 2


def test_complete_with_tools_goes_through_the_rate_limiter(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    acquired: list[tuple[str, int]] = []

    class CountingLimiter:
        def __init__(self, key: tuple[str, int]) -> None:
            self.key = key

        def acquire(self) -> None:
            acquired.append(self.key)

    monkeypatch.setattr(llm, "_limiter", lambda *key: CountingLimiter(key))
    use_settings(monkeypatch, **{f"{SYNTH_PROVIDER}_rpm": 9})
    fake_llm.script(sql_turn())

    llm.complete_with_tools("synthesizer", [], TOOLS)

    assert acquired == [(SYNTH_PROVIDER, 9)]


def test_tool_turn_as_message_echoes_the_calls() -> None:
    message = sql_turn().as_message()

    assert message["role"] == "assistant"
    assert message["tool_calls"][0]["id"] == "call1"
    assert message["tool_calls"][0]["function"]["name"] == "run_sql"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_rate_limiter_allows_calls_up_to_the_cap_without_waiting() -> None:
    clock = FakeClock()
    limiter = llm.RateLimiter(rpm=3, clock=clock, sleep=clock.sleep)

    for _ in range(3):
        limiter.acquire()

    assert clock.sleeps == []


def test_rate_limiter_waits_for_the_oldest_call_to_leave_the_window() -> None:
    clock = FakeClock()
    limiter = llm.RateLimiter(rpm=2, clock=clock, sleep=clock.sleep)
    limiter.acquire()
    clock.now = 10.0
    limiter.acquire()

    limiter.acquire()

    assert clock.sleeps == [50.0]
    assert clock.now == 60.0


def test_limiter_is_shared_per_provider() -> None:
    assert llm._limiter("groq", 5) is llm._limiter("groq", 5)
    assert llm._limiter("groq", 5) is not llm._limiter("mistral", 5)


def test_rpm_cap_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, groq_rpm=0)


def test_backoff_doubles_at_each_attempt() -> None:
    assert [llm.backoff_delay(n, 2.0) for n in range(4)] == [2.0, 4.0, 8.0, 16.0]


def test_embed_returns_one_vector_per_text_in_order(fake_llm: FakeLLM) -> None:
    vectors = llm.embed(["a", "b"])

    assert vectors == [fake_vector("a"), fake_vector("b")]
    assert len(vectors[0]) == EMBEDDING_DIM
    assert fake_llm.embedding_calls[0]["model"] == "mistral/mistral-embed"


def test_embed_restores_input_order_from_response_indexes(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    def shuffled(**kwargs: Any) -> Any:
        response = fake_llm.embedding(**kwargs)
        response.data.reverse()
        return response

    monkeypatch.setattr(llm.litellm, "embedding", shuffled)

    assert llm.embed(["a", "b"]) == [fake_vector("a"), fake_vector("b")]


def test_embed_retries_on_rate_limit(fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    errors = [rate_limit_error()]

    def flaky(**kwargs: Any) -> Any:
        if errors:
            raise errors.pop()
        return fake_llm.embedding(**kwargs)

    monkeypatch.setattr(llm.litellm, "embedding", flaky)

    assert llm.embed(["a"]) == [fake_vector("a")]
    assert fake_llm.sleeps == [2.0]


def test_embed_of_nothing_makes_no_call(fake_llm: FakeLLM) -> None:
    assert llm.embed([]) == []
    assert fake_llm.embedding_calls == []


def test_tracing_is_off_without_langfuse_keys() -> None:
    assert llm._langfuse("", "", "https://cloud.langfuse.com") is None
    assert llm._langfuse("public", "", "https://cloud.langfuse.com") is None


def test_call_is_traced_with_usage_and_no_message_text(
    fake_llm: FakeLLM, langfuse: FakeLangfuse
) -> None:
    fake_llm.script("réponse privée")

    llm.complete("router", MESSAGES)

    assert langfuse.opened == [
        {
            "name": "llm.router",
            "as_type": "generation",
            "model": "mistral/mistral-small-latest",
            "metadata": {"role": "router"},
        }
    ]
    assert langfuse.generation.updates == [
        {"usage_details": {"input": 1, "output": 1}, "cost_details": None}
    ]


def test_embedding_call_is_traced(fake_llm: FakeLLM, langfuse: FakeLangfuse) -> None:
    llm.embed(["a"])

    assert langfuse.opened[0]["name"] == "llm.embedding"


def test_cost_is_traced_when_known(
    fake_llm: FakeLLM, langfuse: FakeLangfuse, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm.litellm, "completion_cost", lambda **_: 0.25)
    fake_llm.script("ok")

    llm.complete("router", MESSAGES)

    assert langfuse.generation.updates[0]["cost_details"] == {"total": 0.25}


def test_track_usage_collects_every_successful_call(
    fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm.litellm, "completion_cost", lambda **_: 0.25)
    fake_llm.script("a", "b")

    with llm.track_usage() as usage:
        llm.complete("router", MESSAGES)
        llm.embed(["x"])
    llm.complete("router", MESSAGES)

    assert [(u.role, u.model, u.cost_usd) for u in usage] == [
        ("router", "mistral/mistral-small-latest", 0.25),
        ("embedding", "mistral/mistral-embed", 0.25),
    ]
    assert usage[0].input_tokens == 1
    assert usage[0].output_tokens == 1


def test_track_usage_records_unknown_cost_as_none(fake_llm: FakeLLM) -> None:
    fake_llm.script("a")

    with llm.track_usage() as usage:
        llm.complete("router", MESSAGES)

    assert usage[0].cost_usd is None


def test_track_usage_skips_failed_calls(fake_llm: FakeLLM) -> None:
    fake_llm.script(TimeoutError("down"))

    with llm.track_usage() as usage, pytest.raises(TimeoutError):
        llm.complete("router", MESSAGES)

    assert usage == []


def test_failed_attempt_is_traced_as_error_without_provider_text(
    fake_llm: FakeLLM, langfuse: FakeLangfuse
) -> None:
    fake_llm.script(rate_limit_error(), "ok")

    llm.complete("router", MESSAGES)

    assert len(langfuse.opened) == 2
    assert langfuse.generation.updates[0] == {
        "level": "ERROR",
        "status_message": "RateLimitError",
    }


def test_fake_llm_fails_on_an_unscripted_call(fake_llm: FakeLLM) -> None:
    with pytest.raises(AssertionError, match="no scripted response"):
        llm.complete("router", MESSAGES)


def test_fake_llm_works_through_a_direct_import(fake_llm: FakeLLM) -> None:
    from common.llm import complete

    fake_llm.script("ok")

    assert complete("router", MESSAGES) == "ok"


@pytest.mark.llm
@pytest.mark.parametrize("role", ["router", "synthesizer", "sql", "judge", "reviewer"])
def test_real_provider_answers_for_role(role: llm.ChatRole) -> None:
    assert llm.complete(role, [{"role": "user", "content": "Reply with: ok"}])


@pytest.mark.llm
def test_real_embedding() -> None:
    assert len(llm.embed(["bonjour"])[0]) == EMBEDDING_DIM


@pytest.mark.llm
@pytest.mark.parametrize("role", ["synthesizer", "judge", "reviewer"])
def test_real_structured_output(role: llm.ChatRole) -> None:
    messages = [{"role": "user", "content": 'Return the JSON object {"score": 2}.'}]

    assert llm.complete(role, messages, Verdict) == Verdict(score=2)
