"""Helpers that tag a Langfuse trace with question type, route, model alias and customer hash.

The raw customer id never reaches a trace: only a salted, truncated SHA-256 digest does.
Building the tags is pure; `tagged_trace` is the only function that touches Langfuse.
"""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from common.settings import Settings

DEFAULT_SALT = "telecomplus-trace"
HASH_LENGTH = 12


def customer_hash(customer_id: str | int, salt: str = DEFAULT_SALT) -> str:
    """Stable short pseudonym for a customer id, safe to store in a trace."""
    text = str(customer_id).strip()
    if not text:
        raise ValueError("customer_id must not be empty")
    digest = hashlib.sha256(f"{salt}:{text}".encode()).hexdigest()
    return digest[:HASH_LENGTH]


def trace_tags(
    question_type: str | None = None,
    route: str | None = None,
    model_alias: str | None = None,
) -> list[str]:
    """Filterable Langfuse tags such as `qtype:sql`, `route:account`, `model:synthesizer`."""
    pairs = (("qtype", question_type), ("route", route), ("model", model_alias))
    return [f"{key}:{value}" for key, value in pairs if value]


def trace_metadata(
    customer_id: str | int | None = None,
    question_type: str | None = None,
    route: str | None = None,
    model_alias: str | None = None,
    salt: str = DEFAULT_SALT,
) -> dict[str, str]:
    """Metadata for a trace. Keys with no value are left out; the customer id is hashed."""
    metadata: dict[str, str] = {}
    if question_type:
        metadata["question_type"] = question_type
    if route:
        metadata["route"] = route
    if model_alias:
        metadata["model_alias"] = model_alias
    if customer_id is not None:
        metadata["customer_hash"] = customer_hash(customer_id, salt)
    return metadata


def trace_update(
    customer_id: str | int | None = None,
    question_type: str | None = None,
    route: str | None = None,
    model_alias: str | None = None,
    salt: str = DEFAULT_SALT,
) -> dict[str, Any]:
    """Keyword arguments for Langfuse `update_current_trace`."""
    update: dict[str, Any] = {
        "tags": trace_tags(question_type, route, model_alias),
        "metadata": trace_metadata(customer_id, question_type, route, model_alias, salt),
    }
    if customer_id is not None:
        update["user_id"] = customer_hash(customer_id, salt)
    return update


@contextmanager
def tagged_trace(
    settings: Settings,
    customer_id: str | int | None = None,
    question_type: str | None = None,
    route: str | None = None,
    model_alias: str | None = None,
) -> Iterator[bool]:
    """Tag every observation created inside the block. Yields False when Langfuse is off.

    Failing to set up tags never breaks the request: the block still runs, untagged.
    """
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        yield False
        return
    from langfuse import propagate_attributes

    update = trace_update(customer_id, question_type, route, model_alias)
    try:
        manager = propagate_attributes(**update)
        manager.__enter__()
    except Exception:  # tracing must never break a request
        yield False
        return
    try:
        yield True
    finally:
        manager.__exit__(None, None, None)
