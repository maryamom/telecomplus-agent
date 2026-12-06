import hashlib
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from common import llm
from common.settings import Settings

EMBEDDING_DIM = 1024  # mistral-embed
NO_CAP_RPM = 1_000_000


def fake_vector(text: str) -> list[float]:
    """Deterministic embedding: same text, same vector."""
    digest = hashlib.sha256(text.encode()).digest()
    return [byte / 255 for byte in digest * (EMBEDDING_DIM // len(digest))]


class FakeLLM:
    """Stands in for LiteLLM under `common.llm`, whatever way callers import that module.

    `script()` queues what the next `complete` calls return: text, a Pydantic object (sent back as
    JSON, like structured output), an `llm.ToolTurn` (tool calls) or an exception to raise.
    An unscripted call fails the test.
    """

    def __init__(self) -> None:
        self.responses: deque[str | BaseModel | Exception] = deque()
        self.calls: list[dict[str, Any]] = []
        self.embedding_calls: list[dict[str, Any]] = []
        self.sleeps: list[float] = []

    def script(self, *responses: str | BaseModel | Exception) -> None:
        self.responses.extend(responses)

    def completion(self, **kwargs: Any) -> SimpleNamespace:
        # Messages are copied: callers keep appending to the same list.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self.responses:
            raise AssertionError("fake_llm: complete() called with no scripted response left")
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        if isinstance(response, llm.ToolTurn):
            message = SimpleNamespace(
                content=response.content,
                tool_calls=[
                    SimpleNamespace(
                        id=c.id, function=SimpleNamespace(name=c.name, arguments=c.arguments)
                    )
                    for c in response.tool_calls
                ],
            )
        else:
            content = response.model_dump_json() if isinstance(response, BaseModel) else response
            message = SimpleNamespace(content=content, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    def embedding(self, **kwargs: Any) -> SimpleNamespace:
        self.embedding_calls.append(kwargs)
        data = [
            {"index": index, "embedding": fake_vector(text)}
            for index, text in enumerate(kwargs["input"])
        ]
        return SimpleNamespace(data=data, usage=SimpleNamespace(prompt_tokens=1))


@pytest.fixture(autouse=True)
def _isolate_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests see the code defaults, whatever `.env` or the shell exports (models, keys, caps)."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    defaults = Settings(_env_file=None)
    monkeypatch.setattr(llm, "get_settings", lambda: defaults)


@pytest.fixture(autouse=True)
def _fresh_embedding_cache() -> None:
    """Each test starts with an empty query-embedding cache (it is process-wide)."""
    llm._embedding_cache.cache_clear()


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    """Scripted LLM with no network, no `.env`, no Langfuse, no real waiting."""
    fake = FakeLLM()
    settings = Settings(
        _env_file=None,
        langfuse_public_key="",
        langfuse_secret_key="",
        mistral_rpm=NO_CAP_RPM,
        groq_rpm=NO_CAP_RPM,
        gemini_rpm=NO_CAP_RPM,
    )
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    monkeypatch.setattr(llm.litellm, "completion", fake.completion)
    monkeypatch.setattr(llm.litellm, "embedding", fake.embedding)
    monkeypatch.setattr(llm.time, "sleep", fake.sleeps.append)
    return fake
