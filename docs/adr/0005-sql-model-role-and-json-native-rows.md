# ADR 0005: A dedicated model role for text-to-SQL, and numbers that stay numbers over MCP

Status: accepted.

## Context

Two things were found while reviewing the SQL path after the full evaluation moved the chat
synthesizer to a small model.

1. **The SQL generator shared the `synthesizer` role.** `sql_engine/generate.py` asked for role
   `synthesizer`, so choosing a small, cheap model for chat answers silently gave the same small
   model to text-to-SQL, where accuracy depends on the model far more than wording does.
   `results/sql_accuracy.json` was produced with `mistral/mistral-large-4` as that role and reports
   39/40 questions correct (relaxed execution match; 25/25 account, 14/15 both). Nothing in the
   engine changed since; only the model behind the shared role did.

2. **Numbers crossed the MCP transport as text.** Postgres returns `NUMERIC` as `Decimal`. The
   `query_data` tool returned it inside `QueryResult.rows` (`list[list[Any]]`), and the JSON
   serialisation of the MCP transport turns a `Decimal` into a string: a correct `34.99` reached the
   graph as `"34.99"`. The evaluation compares those rows with reference rows read directly from
   the database (`float` after `_jsonable`), and `values_equal(34.99, "34.99")` was `False`. Every
   correct numeric result returned through MCP was therefore counted as an execution mismatch,
   while the judge, reading the answer text, rated the same items correct. The baseline reads the
   database directly and was not affected, which is why its execution accuracy looked higher than
   the graph's for the same kind of query. The checkers already compared a `date` with its ISO
   text; numbers had been missed.

## Decisions

1. **Role `sql` for text-to-SQL** (`common/llm.py`, `common/settings.py`, `sql_engine/generate.py`).
   `MODEL_SQL` names the model; when empty, the synthesizer's model is used, so nothing changes
   for an existing configuration. The judge/reviewer independence rule is unchanged (it is about
   the model that writes the answers the judge reads).
2. **`query_data` sends JSON-native rows** (`sql_engine.execute.json_native`): `Decimal` becomes
   `float`, dates become ISO text, before the result leaves the server. In-process callers of
   `sql_engine.api` keep `Decimal`.
3. **`evals.checkers.values_equal` compares a number with a text that is only a number as
   numbers**, as a second line of defence should another transport reintroduce the problem. Two
   texts stay texts (`"0042"` is not `"42"`), booleans are never numbers, and the existing
   tolerance is unchanged (one cent absolute, `1e-6` relative).
4. **The evaluation cache key lists every model that shapes an answer or its grade**: router,
   `sql`, synthesizer, judge and embedding (it listed synthesizer and judge only). Changing the
   router or the SQL model now invalidates cached results, as changing the judge already did.

## Consequences

- Earlier cached evaluation results are invalidated by decision 4; the dated result files remain
  as records of what was measured with which models.
- Execution accuracy measured through the graph must be re-run; the values reported before this
  change under-count correct numeric answers for the reason in context point 2. The unit tests in
  `tests/evals/test_checkers.py`, `tests/mcp_server/test_server.py` and
  `tests/sql_engine/test_generate_api.py` cover the mechanism; the re-measurement is what will
  quantify it, and it must not be stated as a number before it exists in `results/`.
- `MODEL_SQL` is a lever to evaluate on its own: same test set, same judge, only the SQL model
  changes.

## Not done, on purpose

- The relaxed comparator is not loosened beyond the number-as-text case. A query whose result
  set genuinely differs from the reference still fails, even when the answer text is right.
- `evals/testset_v1.jsonl` is frozen. Some of its reference queries are naive (for instance a
  plan price without a filter on the active subscription); a stronger reference set is a new
  version file, validated against the database, not an edit.
