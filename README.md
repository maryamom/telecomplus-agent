# TelecomPlus Agent

A multi-agent customer-support assistant for a fictional telecom operator, TelecomPlus. It answers
questions about a customer's own data (invoices, lines, consumption) through a text-to-SQL engine
behind an MCP server, general questions through retrieval over FAQ PDFs, and proposes write
actions (tickets) that only run after a human confirmation. Portfolio project: no real users,
fictional data.

**Live demo** (Google Cloud Run, scales to zero, first request after a pause takes a few seconds):

- Demo UI (Streamlit, login with a demo token): https://telecomplus-ui-k7esqe2ppq-ew.a.run.app
- API (FastAPI, bearer token required on `/chat` and `/confirm`): https://telecomplus-api-k7esqe2ppq-ew.a.run.app/health

## Results

Every number is produced by a script from the raw files in `results/`:

- [`docs/SUMMARY.md`](docs/SUMMARY.md) — answer quality (single agent vs graph), latency under
  load step by step, where the time goes, security (`make summary`).
- [`docs/RESULTS.md`](docs/RESULTS.md) — method and reading of the evaluation.
- Decisions with their supporting files: [`docs/adr/`](docs/adr/).

Scores are model judgements from an independent LLM judge (a different provider from the answer
models), not human labels. Load tests use Locust with simulated users.

## Architecture

```
user ─▶ FastAPI (/chat, /confirm, bearer token → customer id)
          └─▶ LangGraph supervisor graph
                guard_input ─▶ supervisor ─▶ knowledge (FAQ RAG, pgvector)
                                         ├─▶ account  (text-to-SQL via the Data MCP server)
                                         └─▶ action   (proposal → human approval interrupt)
                synthesize ─▶ guard_output
Data MCP server: the only door to data (Postgres read-only role, per-customer SQL isolation)
Langfuse traces every model and tool call; LiteLLM role aliases pick the models.
```

## Local setup

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/), Docker with Compose.

```bash
make install          # install dependencies with uv
cp .env.example .env  # then fill in your provider keys
make up               # start Postgres 16 + pgvector and Redis
make load-data        # load the Excel tables and index the FAQ PDFs
make check            # lint, type check and unit tests
```

Run it: `uv run python -m mcp_server --transport http` (Data MCP server), then `make api` and
`make ui`. Measure it: `make eval-full`, `make redteam`, `make load-test`, then `make summary`.
`bash scripts/finish_measures.sh` re-runs the fast-path evaluation and load test in one command.

Deployment (Cloud Run, Neon, Upstash, keyless GitHub Actions auth): [`docs/deploy.md`](docs/deploy.md).

## Project layout

| Folder | Purpose |
|---|---|
| `common/` | settings, LLM client (LiteLLM roles, rate limits, retries), shared Pydantic contracts |
| `data/` | loaders: Excel tables to Postgres, FAQ PDFs to pgvector |
| `sql_engine/` | text-to-SQL engine: generate, validate, isolate, execute |
| `context/` | one YAML context file per database |
| `mcp_server/` | Data MCP server, the only door to data |
| `agent/` | LangGraph agents (`baseline.py`, `graph.py`) and guardrails |
| `api/` | FastAPI app |
| `ui/` | Streamlit demo |
| `evals/` | test sets, checkers, judge, runner, red team |
| `load/` | Locust load test |
| `scripts/` | measurement and report scripts |
| `docs/` | plan, results, decisions, deployment |
| `results/` | raw evaluation outputs |
