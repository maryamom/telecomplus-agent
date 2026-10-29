.PHONY: install up down lint type test check test-db eval-smoke eval-full

install:
	uv sync --all-extras

up:
	docker compose up -d --wait

down:
	docker compose down

lint:
	uv run ruff check .
	uv run ruff format --check .

type:
	uv run mypy common data sql_engine mcp_server agent api evals

test:
	uv run pytest -q -m "not db and not llm"

check: lint type test

test-db:
	uv run pytest -q -m db

eval-smoke:
	uv run python -m evals.run_eval --set smoke --runs 1

eval-full:
	uv run python -m evals.run_eval --set full --runs 5
