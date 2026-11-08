"""Public interface of the text-to-SQL engine. Other modules call only this file."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from common.contracts import QueryResult, Session
from common.llm import LLMResponseError
from common.settings import get_settings
from sql_engine.context import ContextError, load_context
from sql_engine.execute import ExecutionError, execute_sql
from sql_engine.generate import generate_sql
from sql_engine.isolate import IsolationError, isolate_sql
from sql_engine.validate import SqlRejected, validate_sql

MAX_RETRIES = 2

Executor = Callable[[str], tuple[list[str], list[list[Any]]]]


def answer_query(question: str, session: Session, context_path: Path) -> QueryResult:
    """Answer a natural-language question with one validated, isolated, read-only query.

    `context_path` is the YAML context file of the target database, the only thing that
    changes between databases. The customer filter uses `session.customer_id`, never a value
    found in `question` or in model output. Generated SQL runs only after `sql_engine.validate`
    and `sql_engine.isolate`, on the read-only connection (`database_url_ro`).

    A rejected query or a database error is sent back to the model, at most `MAX_RETRIES` times.

    Failures are returned, not raised: a query that cannot be generated, is rejected or fails
    gives a `QueryResult` with `error` set and no rows. `sql` is None if no query was generated.
    """
    return answer_query_on(question, session, context_path, get_settings().database_url_ro)


def answer_query_on(
    question: str, session: Session, context_path: Path, db_url: str
) -> QueryResult:
    """`answer_query` on another read-only database (same context-file contract)."""
    return run_pipeline(question, session, context_path, lambda sql: execute_sql(sql, db_url))


def run_pipeline(
    question: str, session: Session, context_path: Path, execute: Executor
) -> QueryResult:
    """`answer_query` with the database call injected, so the retry logic is testable offline."""
    try:
        context = load_context(context_path)
    except ContextError as exc:
        return QueryResult(error=f"context error: {exc}")

    feedback: list[tuple[str, str]] = []
    last_sql: str | None = None
    for _ in range(MAX_RETRIES + 1):
        try:
            generated = generate_sql(question, context, feedback)
        except (ValidationError, LLMResponseError) as exc:
            return QueryResult(sql=last_sql, error=f"no usable query generated: {exc}")
        except Exception as exc:  # provider failure such as an exhausted rate limit
            return QueryResult(sql=last_sql, error=f"generation failed: {type(exc).__name__}")
        last_sql = generated.sql
        try:
            checked = validate_sql(generated.sql, context)
            safe = isolate_sql(checked, context, session.customer_id)
            columns, rows = execute(safe)
        except (SqlRejected, ExecutionError) as exc:
            feedback.append((generated.sql, str(exc)))
            continue
        except IsolationError as exc:
            return QueryResult(sql=generated.sql, error=f"isolation failed: {exc}")
        return QueryResult(sql=safe, columns=columns, rows=rows)
    return QueryResult(sql=last_sql, error=feedback[-1][1])
