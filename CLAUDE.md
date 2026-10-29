# TelecomPlus Agent

Multi-agent customer-support assistant for a fictional telecom operator (TelecomPlus).
It is a portfolio project: every number in the README must come from a script output in `results/`.
The full build plan is in `docs/PLAN.md`. Read the phase your task belongs to before coding.

# Architecture (short)

- `common/`      shared code: settings, LLM client, Pydantic contracts. Small and stable.
- `data/`        loaders: Excel tables -> Postgres, FAQ PDFs -> pgvector.
- `sql_engine/`  general text-to-SQL engine: introspect, generate, validate, isolate, execute.
- `context/`     one YAML context file per database (schema catalog, glossary, examples, policy).
- `mcp_server/`  FastMCP "Data MCP server": tools, resources, prompts. The only door to data.
- `agent/`       LangGraph agents (`baseline.py`, `graph.py`, `agents/`) and `guardrails/`.
- `api/`         FastAPI (`/health`, `/chat`, `/confirm`).
- `ui/`          Streamlit demo.
- `evals/`       test sets, checkers, LLM judge, runner, regression gate.
- `gateway/`     LiteLLM config. `k8s/` manifests. `.github/workflows/` CI and CD.
- `docs/`        plan, ADRs, metrics, compliance. `results/` raw evaluation outputs.

Data stores: Postgres 16 + pgvector (customer tables and FAQ vectors), Redis (cache, rate limits).
Observability: Langfuse.

# Conventions

- Python 3.11, type hints everywhere, ruff for lint and format, mypy must pass.
- Pydantic v2 for every object that crosses a module boundary.
  Shared models live ONLY in `common/contracts.py`; change them only when your task says so.
- All LLM and embedding calls go through `common/llm.py` (LiteLLM) using role aliases:
  `router`, `synthesizer`, `judge`, `reviewer`, `embedding`. Never hardcode a provider model name elsewhere.
  `judge` and `reviewer` must use models from a different provider than `synthesizer`.
- Providers are on FREE tiers (Mistral, Groq, Gemini): rate limits are tight. `common/llm.py` must retry on HTTP 429
  with exponential backoff and honour a per-provider requests-per-minute cap from settings. Evaluation runs must be
  resumable (cache finished items on disk) so a daily quota cut never loses a run.
- Trace every LLM call and every MCP tool call with Langfuse.
- Configuration comes from environment variables through `common/settings.py` (pydantic-settings).
- SQL produced by an LLM is NEVER executed without `sql_engine.validate` and `sql_engine.isolate`.
- The customer id ALWAYS comes from the authenticated session, never from model output or user text.
- Prefer small, pure functions that are easy to unit test.

# Tests

- Unit tests must never call a real LLM or the network: use the `fake_llm` fixture in `tests/conftest.py`.
- Tests that need Postgres or Redis are marked `@pytest.mark.db`.
- Tests that call a real LLM are marked `@pytest.mark.llm`. Both markers are excluded from `make check`.
- Every new module comes with tests, including at least one failure case.

# How to build and test

- Install: `make install`
- Start Postgres and Redis: `make up`
- Run all checks: `make check`   <- must be green before any commit
- Database tests: `make test-db` (needs `make up`)
- Evaluation: `make eval-smoke` (20 questions) and `make eval-full`

# Workflow rules

- Work ONLY on local git branches. Never push, never use `gh`, never merge into `main`.
  An integration script reviews and merges your branch after you finish.
- One task = one branch = one commit series. Branch name: `agent-<n>/<short-task-name>`.
- Only edit the files and folders listed under "Owns" at the top of your task file.
  If you need a change elsewhere, do not make it: write it under "Open questions" in your summary.
- Commit only when `make check` is green.
- Never delete, skip or weaken a test to get green. Fix the code, or explain the problem in your summary.
- If you are stuck after 3 attempts on the same failure, commit what works, write the blocker
  in your summary, and stop.
- At the end of every task, write a summary file (path given in the instructions): what changed,
  how it was tested, results of any measurement, open questions.

# Integrity rules (portfolio project: these protect the author in interviews)

- Never write a metric by hand. Numbers in docs, README and CV drafts are produced by scripts from `results/`.
- Frozen files: `evals/testset_v*.jsonl`, `evals/redteam_v*.jsonl` and `results/baseline.json` are created
  once by the task that says so, then never edited. A change means a new version file (`_v2`).
- Labels or judgements produced by a model are "reviewer labels" or "model judgements".
  Never call them human labels, in code, docs, README or CV drafts.
- A test set item is final only after an automatic check passed: reference SQL runs and matches the expected
  answer, or the FAQ passage cited actually supports it. Items that fail are fixed or dropped, never kept as is.
- Decisions written in ADRs must cite the result file that supports them.
- The project has no real users. Load tests use Locust and are always called "simulated users", never "users".
- Fixed measurement sizes (they match the author's CV, keep them): 40 SQL questions (the account + both items of
  `testset_v1`), 20 red-team attacks, false refusals measured on the ~100 legitimate test questions,
  load test = 20 simulated users.

# Never

- Read or edit `.env`.
- `git push`, any `gh` command, `git merge` into `main`.
- `rm -rf`.
- Add a dependency without `uv add` and a line in your summary explaining why.
- Mention Claude in a commit: no "Co-Authored-By" line, no "Generated with Claude" text, no AI attribution of any kind.
  Commit messages describe the change only.
