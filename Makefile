.PHONY: install up down load-data lint type test check test-db eval-smoke eval-full metrics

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
	uv run mypy common data sql_engine mcp_server agent api evals scripts

test:
	uv run pytest -q -m "not db and not llm"

check: lint type test

test-db:
	uv run pytest -q -m db

eval-smoke:
	uv run python -m evals.run_eval --set smoke --runs 1

eval-full:
	uv run python -m evals.run_eval --set full --runs 5

metrics:
	uv run python -m scripts.build_metrics
