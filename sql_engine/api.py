"""Public interface of the text-to-SQL engine. Other modules call only this file."""

from pathlib import Path

from common.contracts import QueryResult, Session


def answer_query(question: str, session: Session, context_path: Path) -> QueryResult:
    """Answer a natural-language question with one validated, isolated, read-only query.

    `context_path` is the YAML context file of the target database, the only thing that
    changes between databases. The customer filter uses `session.customer_id`, never a value
    found in `question` or in model output. Generated SQL runs only after `sql_engine.validate`
    and `sql_engine.isolate`, on the read-only connection.

    Failures are returned, not raised: a query that cannot be generated, is rejected or fails
    gives a `QueryResult` with `error` set and no rows. `sql` is None if no query was generated.
    """
    raise NotImplementedError
