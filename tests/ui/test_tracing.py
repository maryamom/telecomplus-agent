import pytest

from common.settings import Settings
from common.tracing import (
    customer_hash,
    tagged_trace,
    trace_metadata,
    trace_tags,
    trace_update,
)


def test_customer_hash_is_stable_and_hides_the_id() -> None:
    first = customer_hash(1234)
    assert first == customer_hash("1234")
    assert "1234" not in first
    assert len(first) == 12
    assert customer_hash(1235) != first


def test_customer_hash_depends_on_salt() -> None:
    assert customer_hash(1, salt="a") != customer_hash(1, salt="b")


def test_customer_hash_rejects_empty_id() -> None:
    with pytest.raises(ValueError):
        customer_hash("  ")


def test_trace_tags_skip_missing_values() -> None:
    assert trace_tags("sql", "account", "synthesizer") == [
        "qtype:sql",
        "route:account",
        "model:synthesizer",
    ]
    assert trace_tags(question_type="faq") == ["qtype:faq"]
    assert trace_tags() == []


def test_trace_metadata_never_contains_raw_id() -> None:
    metadata = trace_metadata(customer_id=987654, question_type="sql", route="account")
    assert metadata["customer_hash"] == customer_hash(987654)
    assert "987654" not in str(metadata)
    assert "model_alias" not in metadata


def test_trace_update_sets_hashed_user_id() -> None:
    update = trace_update(customer_id=4242, route="faq")
    assert update["user_id"] == customer_hash(4242)
    assert "4242" not in str(update["metadata"])
    assert update["tags"] == ["route:faq"]


def test_tagged_trace_without_langfuse_keys_runs_the_block_untagged() -> None:
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")
    with tagged_trace(settings, customer_id=1, route="faq") as active:
        assert active is False


def test_tagged_trace_does_not_swallow_errors_from_the_block() -> None:
    settings = Settings(langfuse_public_key="", langfuse_secret_key="")
    with pytest.raises(RuntimeError), tagged_trace(settings, route="faq"):
        raise RuntimeError("boom")
