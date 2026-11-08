# TelecomPlus Agent

A multi-agent customer-support assistant for a fictional telecom operator, TelecomPlus. It answers questions about a customer's own data (invoices, lines, consumption) through a text-to-SQL engine, and general questions through retrieval over FAQ PDFs. This is a portfolio project with no real users. Metrics will be added here only once they are produced by scripts from `results/`.

## Local setup

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/), Docker with Compose.

```bash
make install        # install dependencies with uv
cp .env.example .env  # then fill in your provider keys
make up             # start Postgres 16 + pgvector and Redis
make load-data      # load the Excel tables and index the FAQ PDFs
make check          # lint, type check and unit tests
```

Other useful targets: `make test-db` (tests needing Postgres), `make down`, `make metrics`.

Ask the baseline agent a question from the command line:

```bash
uv run python -m agent.baseline "question" --customer <id>
```

Run the API:

```bash
uv run uvicorn api.main:app --reload
```

Endpoints: `GET /health`, `POST /chat`.

**Warning:** `/chat` is for local use only. It takes `customer_id` from the request body, so it must not be exposed until an authentication layer derives `customer_id` from the session (planned for a later wave).

## Project layout

| Folder | Purpose |
|---|---|
| `common/` | settings, LLM client, shared Pydantic contracts |
| `data/` | loaders: Excel tables to Postgres, FAQ PDFs to pgvector |
| `sql_engine/` | text-to-SQL engine: generate, validate, isolate, execute |
| `context/` | one YAML context file per database |
| `mcp_server/` | MCP server, the only door to data |
| `agent/` | LangGraph agents and guardrails (`baseline.py` is the Phase 0 agent) |
| `api/` | FastAPI app |
| `ui/` | Streamlit demo |
| `evals/` | test sets, checkers, judge, runner |
| `scripts/` | helper scripts, e.g. `build_metrics.py` |
| `docs/` | plan, metrics, decisions |
| `results/` | raw evaluation outputs |

See `docs/PLAN.md` for the full build plan.
