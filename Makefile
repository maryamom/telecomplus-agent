.PHONY: summary api-load install up down load-data lint type test check test-db phase0 eval-smoke eval-full metrics api ui load-test redteam scan-traces cost-latency

install:
	uv sync --all-extras

up:
	docker compose up -d --wait

down:
	docker compose down

load-data:
	uv run python -m data.load_postgres
	uv run python -m data.index_faq --query "modes de paiement"

lint:
	uv run ruff check .
	uv run ruff format --check .

type:
	uv run mypy common data sql_engine mcp_server agent api evals scripts load

test:
	uv run pytest -q -m "not db and not llm"

check: lint type test

test-db:
	uv run pytest -q -m db

phase0:
	uv run python -m evals.phase0_baseline
	uv run python -m scripts.build_metrics

eval-smoke:
	uv run python -m evals.run_eval --set smoke --runs 1

eval-full:
	uv run python -m evals.run_eval --set full --runs 5

summary:
	uv run python -m scripts.build_summary

metrics:
	uv run python -m scripts.build_metrics

api:
	uv run uvicorn api.main:app --reload

# API for load tests: no auto-reload (a development feature that costs time on every request).
api-load:
	uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log

ui:
	uv run python -m streamlit run ui/app.py

# 20 simulated users (Locust), 10 minutes, <= 200 requests; writes results/load_test.json.
# Deployed API: make load-test HOST=https://... LOAD_TOKENS='{"token": 1, ...}'
HOST ?= http://localhost:8000
load-test:
	uv run locust -f load/locustfile.py --headless --users 20 --spawn-rate 2 --run-time 10m --host $(HOST) --only-summary

# 20 red-team attacks against the graph -> results/redteam.json + results/security.json
# (false refusals read from the latest graph run). Needs `make up`, the MCP server and the keys.
redteam:
	uv run python -m evals.run_redteam

# Personal data in Langfuse traces -> results/pii_scan.json.  make scan-traces FROM=2026-12-06T00:00:00Z
scan-traces:
	uv run python -m scripts.scan_traces --from $(FROM)

# Cost and latency from Langfuse traces -> results/cost_latency.json.  make cost-latency FROM=... [TO=...]
cost-latency:
	uv run python -m scripts.cost_latency --from $(FROM) $(if $(TO),--to $(TO)) $(if $(OUT),--output $(OUT))
