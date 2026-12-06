# TelecomPlus Agent: the FastAPI service, with the Data MCP server running inside the same container.
# Build: docker build -t telecomplus-agent .   Run: see docs/deploy.md (needs Postgres, Redis, keys).

# ---- dependencies: resolve and install from the lock file with uv ----
FROM python:3.11-slim AS deps
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Dependencies first, in their own layer, so a code change does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY . .
RUN uv sync --frozen --no-dev

# ---- runtime: no uv, no build tools, non-root user ----
FROM python:3.11-slim AS runtime
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=deps --chown=app:app /app /app
# PYTHONPATH: the project is not an installed package, and console scripts such as `streamlit`
# do not put the working directory on sys.path, so `import ui.client` would fail without it.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    PORT=8080 \
    MCP_URL=http://127.0.0.1:8001/mcp
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8080')}/health\", timeout=4)"
CMD ["sh", "docker/start.sh"]
