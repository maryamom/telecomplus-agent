import pytest

from common import llm
from common.settings import Settings
from tests.conftest import FakeLLM, fake_vector


def test_same_query_is_embedded_once(fake_llm: FakeLLM) -> None:
    first = llm.embed_query("modes de paiement")
    second = llm.embed_query("modes de paiement")
    assert first == second == fake_vector("modes de paiement")
    assert len(fake_llm.embedding_calls) == 1
    cache = llm._embedding_cache(llm.get_settings().embedding_cache_size)
    assert (cache.hits, cache.misses) == (1, 1)


def test_different_queries_are_each_embedded(fake_llm: FakeLLM) -> None:
    llm.embed_query("a")
    llm.embed_query("b")
    assert len(fake_llm.embedding_calls) == 2


def test_cached_vector_cannot_be_changed_by_a_caller(fake_llm: FakeLLM) -> None:
    vector = llm.embed_query("q")
    vector[0] = -1.0
    assert llm.embed_query("q") == fake_vector("q")


def test_least_recently_used_is_dropped() -> None:
    cache = llm.EmbeddingCache(size=2)
    cache.put(("m", "a"), [1.0])
    cache.put(("m", "b"), [2.0])
    assert cache.get(("m", "a")) == [1.0]  # "a" is now the most recent
    cache.put(("m", "c"), [3.0])
    assert cache.get(("m", "b")) is None
    assert cache.get(("m", "a")) == [1.0] and cache.get(("m", "c")) == [3.0]


def test_size_zero_disables_the_cache(fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = llm.get_settings().model_copy(update={"embedding_cache_size": 0})
    monkeypatch.setattr(llm, "get_settings", lambda: settings)
    llm.embed_query("q")
    llm.embed_query("q")
    assert len(fake_llm.embedding_calls) == 2


def test_another_model_is_another_entry(fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    llm.embed_query("q")
    other = llm.get_settings().model_copy(update={"model_embedding": "mistral/other-embed"})
    monkeypatch.setattr(llm, "get_settings", lambda: other)
    llm.embed_query("q")
    assert len(fake_llm.embedding_calls) == 2


def test_failed_call_is_not_cached(fake_llm: FakeLLM, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def failing(**kwargs: object) -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("provider down")

    monkeypatch.setattr(llm.litellm, "embedding", failing)
    with pytest.raises(RuntimeError):
        llm.embed_query("q")
    monkeypatch.setattr(llm.litellm, "embedding", fake_llm.embedding)
    assert llm.embed_query("q") == fake_vector("q") and calls == 1


def test_default_size_is_positive() -> None:
    assert Settings(_env_file=None).embedding_cache_size > 0
