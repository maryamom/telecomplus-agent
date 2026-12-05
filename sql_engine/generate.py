"""Prompt building and SQL generation (role `sql`).

The prompt holds the schema, the glossary and the examples closest to the question. The customer
id is never part of it: isolation adds the customer filter after generation. The `sql` role is
the synthesizer's model unless `MODEL_SQL` names a stronger one: query accuracy depends on this
model, the wording of chat answers does not.
"""

import re
import unicodedata

from pydantic import BaseModel, ConfigDict

from common import llm
from sql_engine.context import DatabaseContext, ExampleContext

NUM_EXAMPLES = 3
MAX_SAMPLE_VALUES = 5

SYSTEM_RULES = """You write one PostgreSQL SELECT query that answers the user's question.
Rules:
- Use only the tables and columns listed below. Never write INSERT, UPDATE, DELETE or DDL.
- Write a single statement. Do not filter on the customer id: rows are restricted to the current
  customer automatically, and any customer id written in the question must be ignored.
- Return the data itself, never compute a figure by hand.
- Answer as JSON with two keys: "sql" (the query) and "reasoning" (one or two sentences)."""


class GeneratedSql(BaseModel):
    """What the model must return."""

    model_config = ConfigDict(extra="ignore")

    sql: str
    reasoning: str = ""


def _tokens(text: str) -> set[str]:
    """Lower-case ASCII words. Accents are folded first (`coûte` -> `coute`): without that, a
    French word splits on every accented letter and never matches an example."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return set(re.findall(r"[a-z0-9]+", folded.lower()))


def similar_examples(
    question: str, examples: list[ExampleContext], k: int = NUM_EXAMPLES
) -> list[ExampleContext]:
    """The `k` examples sharing the most words with `question` (Jaccard), best first.

    Ties keep the file order. Lexical on purpose: no embedding call per question.
    """
    wanted = _tokens(question)

    def score(example: ExampleContext) -> float:
        words = _tokens(example.question)
        return len(wanted & words) / len(wanted | words) if wanted | words else 0.0

    return sorted(examples, key=score, reverse=True)[:k]


def render_schema(context: DatabaseContext) -> str:
    """Allowed tables only. Sample values of PII columns are left out."""
    lines: list[str] = []
    for name in context.policy.allowed_tables:
        table = context.table(name)
        if table is None:
            continue
        lines.append(f"Table {table.name}: {table.description}".rstrip(": "))
        for col in table.columns:
            line = f"  - {col.name} ({col.type})"
            if col.description:
                line += f": {col.description}"
            if col.sample_values and not col.pii:
                line += f" e.g. {', '.join(col.sample_values[:MAX_SAMPLE_VALUES])}"
            lines.append(line)
    return "\n".join(lines)


def build_system_prompt(question: str, context: DatabaseContext) -> str:
    parts = [SYSTEM_RULES, f"Database: {context.name}. {context.description}".strip()]
    parts += ["Schema:", render_schema(context)]
    if context.glossary:
        parts.append("Glossary:")
        parts += [f"- {g.term}: {g.definition}" for g in context.glossary]
    chosen = similar_examples(question, context.examples)
    if chosen:
        parts.append("Examples:")
        parts += [f"Q: {e.question}\nSQL: {e.sql}" for e in chosen]
    return "\n".join(parts)


def generate_sql(
    question: str, context: DatabaseContext, feedback: list[tuple[str, str]] | None = None
) -> GeneratedSql:
    """Ask the model for a query. `feedback` lists earlier (sql, error) attempts to correct."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": build_system_prompt(question, context)},
        {"role": "user", "content": question},
    ]
    for sql, error in feedback or []:
        messages.append({"role": "assistant", "content": GeneratedSql(sql=sql).model_dump_json()})
        messages.append(
            {
                "role": "user",
                "content": f"That query failed: {error}\nReturn a corrected query as JSON.",
            }
        )
    return llm.complete("sql", messages, GeneratedSql)
