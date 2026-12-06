"""The only door to LLM and embedding providers: LiteLLM behind role aliases.

Each attempt waits for a slot under the provider's requests-per-minute cap and is traced in
Langfuse. HTTP 429 is retried here with exponential backoff, so retries also count against the cap.
Traces hold metadata only (role, model, usage, cost, errors), never message text: PII masking is
not implemented yet and traces leave the machine.
"""

import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Literal, TypeVar, get_args, overload

from pydantic import BaseModel, ConfigDict, Field

from common.settings import Settings, get_settings

# Must be set before importing litellm. By default its import loads `.env` into the environment
# and may download a price map; configuration comes from settings and tests stay offline.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm
from langfuse import Langfuse
from litellm.exceptions import RateLimitError

ChatRole = Literal["router", "synthesizer", "sql", "judge", "reviewer"]

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

PROVIDERS = ("mistral", "groq", "gemini", "openai")
EMBEDDING_ROLE = "embedding"
WINDOW_SECONDS = 60.0
# Retries belong to this module only: SDK retries would skip the requests-per-minute cap.
NO_LIBRARY_RETRIES: dict[str, Any] = {"num_retries": 0, "max_retries": 0}


class LLMResponseError(RuntimeError):
    """The provider answered without any usable content."""


class ToolCall(BaseModel):
    """One function call requested by the model. `arguments` is the raw JSON text it wrote."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: str


class ToolTurn(BaseModel):
    """One model turn when tools are offered: text, tool calls, or both."""

    model_config = ConfigDict(frozen=True)

    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation before the tool results."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


class Usage(BaseModel):
    """Tokens and cost of one successful provider call. `cost_usd` is None when LiteLLM's price
    map does not know the model; it is LiteLLM's list price, not what a free tier bills."""

    model_config = ConfigDict(frozen=True)

    role: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None


_usage_log: ContextVar[list[Usage] | None] = ContextVar("llm_usage_log", default=None)


@contextmanager
def track_usage() -> Iterator[list[Usage]]:
    """Collect the `Usage` of every successful call made inside the block, in call order."""
    log: list[Usage] = []
    token = _usage_log.set(log)
    try:
        yield log
    finally:
        _usage_log.reset(token)


class RateLimiter:
    """Sliding-window cap on calls per minute. Safe to share between threads."""

    def __init__(
        self,
        rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a call is allowed, then record it."""
        while True:
            with self._lock:
                now = self._clock()
                while self._calls and now - self._calls[0] >= WINDOW_SECONDS:
                    self._calls.popleft()
                if len(self._calls) < self._rpm:
                    self._calls.append(now)
                    return
                wait = WINDOW_SECONDS - (now - self._calls[0])
            self._sleep(wait)


@lru_cache
def _limiter(provider: str, rpm: int) -> RateLimiter:
    return RateLimiter(rpm)


@lru_cache
def _langfuse(public_key: str, secret_key: str, host: str) -> Langfuse | None:
    if not (public_key and secret_key):
        return None
    return Langfuse(public_key=public_key, secret_key=secret_key, base_url=host)


def provider_of(model: str) -> str:
    """Return the provider of a LiteLLM model string such as `groq/openai/gpt-oss-120b`."""
    provider = model.split("/", 1)[0]
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider in model {model!r}, expected one of {PROVIDERS}")
    return provider


def model_for(role: ChatRole, settings: Settings) -> str:
    """Return the model of a chat role. Graders must not share the synthesizer's provider.

    `sql` (text-to-SQL) has its own model so query generation can use a stronger model than
    the one writing chat answers; when `MODEL_SQL` is unset it is the synthesizer's model.
    """
    if role not in get_args(ChatRole):
        raise ValueError(f"unknown chat role {role!r}, expected one of {get_args(ChatRole)}")
    if role == "sql":
        return settings.model_sql or settings.model_synthesizer
    model: str = getattr(settings, f"model_{role}")
    if role in ("judge", "reviewer") and provider_of(model) == provider_of(
        settings.model_synthesizer
    ):
        raise ValueError(f"role {role!r} must use another provider than the synthesizer")
    return model


def backoff_delay(attempt: int, base_seconds: float) -> float:
    """Seconds to wait after failed attempt number `attempt` (0-based)."""
    return float(base_seconds * 2**attempt)


def _cost(response: Any) -> float | None:
    try:
        return float(litellm.completion_cost(completion_response=response))
    except Exception:  # LiteLLM raises a bare Exception for models missing from its price map.
        return None


def _record_usage(generation: Any, role: str, model: str, response: Any) -> None:
    """Send usage and cost to the Langfuse generation and to the active `track_usage` log."""
    usage = getattr(response, "usage", None)
    record = Usage(
        role=role,
        model=model,
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        cost_usd=_cost(response),
    )
    if (log := _usage_log.get()) is not None:
        log.append(record)
    if generation is not None:
        generation.update(
            usage_details={"input": record.input_tokens, "output": record.output_tokens},
            cost_details=None if record.cost_usd is None else {"total": record.cost_usd},
        )


@contextmanager
def _generation(role: str, model: str, settings: Settings) -> Iterator[Any]:
    """Yield a Langfuse generation for one attempt, or None when Langfuse is not configured."""
    client = _langfuse(
        settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host
    )
    if client is None:
        yield None
        return
    with client.start_as_current_observation(
        name=f"llm.{role}", as_type="generation", model=model, metadata={"role": role}
    ) as generation:
        try:
            yield generation
        except Exception as exc:
            # The type only: provider error messages can quote the prompt.
            generation.update(level="ERROR", status_message=type(exc).__name__)
            raise


def _send(role: str, model: str, settings: Settings, call: Callable[[str | None], R]) -> R:
    """Run one provider call under the cap, with tracing and retries on HTTP 429."""
    provider = provider_of(model)
    api_key: str = getattr(settings, f"{provider}_api_key")
    limiter = _limiter(provider, getattr(settings, f"{provider}_rpm"))
    attempt = 0
    while True:
        limiter.acquire()
        try:
            with _generation(role, model, settings) as generation:
                response = call(api_key or None)
                _record_usage(generation, role, model, response)
                return response
        except RateLimitError:
            if attempt >= settings.llm_max_retries:
                raise
            time.sleep(backoff_delay(attempt, settings.llm_backoff_seconds))
            attempt += 1


@overload
def complete(
    role: ChatRole, messages: list[dict[str, Any]], response_model: None = None
) -> str: ...


@overload
def complete(role: ChatRole, messages: list[dict[str, Any]], response_model: type[T]) -> T: ...


def complete(
    role: ChatRole, messages: list[dict[str, Any]], response_model: type[T] | None = None
) -> str | T:
    """Return the model's text, or a validated `response_model` instance.

    Raises pydantic.ValidationError when structured output does not match `response_model`,
    LLMResponseError on an empty answer, and litellm.RateLimitError once retries are exhausted.
    """
    settings = get_settings()
    model = model_for(role, settings)
    options: dict[str, Any] = {} if response_model is None else {"response_format": response_model}

    def call(api_key: str | None) -> Any:
        return litellm.completion(
            model=model,
            messages=messages,
            api_key=api_key,
            timeout=settings.llm_timeout_seconds,
            **NO_LIBRARY_RETRIES,
            **options,
        )

    content: str | None = _send(role, model, settings, call).choices[0].message.content
    if not content:
        raise LLMResponseError(f"empty answer from {model}")
    return content if response_model is None else response_model.model_validate_json(content)


def complete_with_tools(
    role: ChatRole,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: Literal["auto", "none"] = "auto",
) -> ToolTurn:
    """Return the model's next turn when it may call `tools` (OpenAI function schemas).

    With `tool_choice="none"` the model must answer in text. Raises LLMResponseError when the
    turn has neither text nor tool calls, and litellm.RateLimitError once retries are exhausted.
    """
    if not tools:
        raise ValueError("complete_with_tools needs at least one tool")
    settings = get_settings()
    model = model_for(role, settings)

    def call(api_key: str | None) -> Any:
        return litellm.completion(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            api_key=api_key,
            timeout=settings.llm_timeout_seconds,
            **NO_LIBRARY_RETRIES,
        )

    message = _send(role, model, settings, call).choices[0].message
    turn = ToolTurn(
        content=message.content or None,
        tool_calls=[
            ToolCall(
                id=c.id or f"call_{index}",  # some providers send no id
                name=c.function.name,
                arguments=c.function.arguments or "{}",
            )
            for index, c in enumerate(getattr(message, "tool_calls", None) or [])
        ],
    )
    if turn.content is None and not turn.tool_calls:
        raise LLMResponseError(f"empty answer from {model}")
    return turn


def embed(texts: list[str]) -> list[list[float]]:
    """Return one embedding per text, in the same order."""
    if not texts:
        return []
    settings = get_settings()
    model = settings.model_embedding

    def call(api_key: str | None) -> Any:
        return litellm.embedding(
            model=model,
            input=texts,
            api_key=api_key,
            timeout=settings.llm_timeout_seconds,
            **NO_LIBRARY_RETRIES,
        )

    items = _send(EMBEDDING_ROLE, model, settings, call).data
    return [item["embedding"] for item in sorted(items, key=lambda item: item["index"])]


class EmbeddingCache:
    """Thread-safe LRU cache of query vectors, keyed by (model, text). Counts hits and misses."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.hits = 0
        self.misses = 0
        self._items: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str]) -> list[float] | None:
        with self._lock:
            vector = self._items.get(key)
            if vector is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return list(vector)

    def put(self, key: tuple[str, str], vector: list[float]) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._items[key] = list(vector)
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)


@lru_cache
def _embedding_cache(size: int) -> EmbeddingCache:
    return EmbeddingCache(size)


def embed_query(text: str) -> list[float]:
    """Embedding of one search query, served from memory when the same text was embedded before.

    Use it for queries only: indexing calls `embed` directly so documents are never cached.
    """
    settings = get_settings()
    cache = _embedding_cache(settings.embedding_cache_size)
    key = (settings.model_embedding, text)
    if (vector := cache.get(key)) is not None:
        return vector
    vector = embed([text])[0]
    cache.put(key, vector)
    return vector
