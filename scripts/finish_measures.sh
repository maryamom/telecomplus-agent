#!/usr/bin/env bash
# Finish the fast-path measurements in one command (local machine, WSL):
#   1. update `main`, start Postgres/Redis, the Data MCP server and the API (fast path on);
#   2. resume the evaluation of the fast-path graph (100 items x 2; finished items are cached);
#   3. run the load test (20 simulated users, 10 min) and the per-step latency from Langfuse;
#   4. stop the servers, commit the new result files on a new branch and push that branch.
#
# Usage: bash scripts/finish_measures.sh
# Never touches `.env` (keys are read from it by the Python code only), never pushes `main`.
# If the judge's daily quota runs out, it stops after step 2: run it again the next day.
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$(pwd)
LOGS="$ROOT/results/.cache/finish_measures"
mkdir -p "$LOGS"

# Same setup as the 2026-12-06 measurements: the local Postgres/Redis of the first worktree,
# the OpenAI cap of the account, and the latency fast path.
export DATABASE_URL="postgresql://postgres:postgres@localhost:5433/telecomplus"
export DATABASE_URL_RO="postgresql://agent_ro:agent_ro@localhost:5433/telecomplus"
export REDIS_URL="redis://localhost:6380/0"
export OPENAI_RPM=2000
export GRAPH_FAST_PATH=true
PG_CONTAINER=telecomplus-agent-agent1-postgres-1
REDIS_CONTAINER=telecomplus-agent-agent1-redis-1

step() { printf '\n=== %s ===\n' "$*"; }
port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
wait_http() {  # wait until a URL answers anything (even 401), at most $2 seconds
  for _ in $(seq "$2"); do
    if curl -s -o /dev/null "$1"; then return 0; fi
    sleep 1
  done
  echo "no answer from $1 after $2 s (log: $3)" >&2
  return 1
}

PIDS=()
cleanup() { for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done; }
trap cleanup EXIT

step "1/4 Update main and start the services"
if [ -n "$(git status --porcelain -- . ':!results')" ]; then
  echo "Uncommitted code changes: commit or stash them first." >&2
  exit 1
fi
git checkout main
git pull --ff-only origin main
for port in 8000 8001; do
  if port_busy "$port"; then
    echo "Port $port is already used: stop the MCP server / API in the other tabs (Ctrl+C)." >&2
    exit 1
  fi
done
docker start "$PG_CONTAINER" "$REDIS_CONTAINER" > /dev/null
uv run python -m mcp_server --transport http > "$LOGS/mcp.log" 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:8001/mcp" 120 "$LOGS/mcp.log"
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log > "$LOGS/api.log" 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:8000/health" 120 "$LOGS/api.log"
echo "MCP server and API are up (logs in $LOGS)"

step "2/4 Evaluation of the fast-path graph (resumes from the cache)"
if ! uv run python -m evals.run_eval --set full --runs 2 --agent graph; then
  # Exit 1 = unfinished pairs (judge quota) or a regression gate message; the summary file
  # is only written when every pair is done.
  if ! ls results/*_graph-fast2.json > /dev/null 2>&1; then
    echo "Evaluation unfinished (judge quota?). Run this script again later: nothing is lost." >&2
    exit 1
  fi
fi

step "3/4 Load test (20 simulated users, 10 minutes) and per-step latency"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
LOAD_OUTPUT=results/load_test_fast2.json make load-test
sleep 30  # let the last traces reach Langfuse
make cost-latency FROM="$START" OUT=results/cost_latency_load_fast2.json

step "4/4 Stop the services, commit the results on a branch, push the branch"
cleanup
trap - EXIT
BRANCH="measures/fast-path-v2-$(date +%Y%m%d-%H%M)"
git checkout -b "$BRANCH"
git add results/*_graph-fast2.json results/load_test_fast2.json results/cost_latency_load_fast2.json
git commit -m "Add fast-path v2 evaluation, load test and per-step latency"
git push -u origin "$BRANCH"
git checkout main
echo
echo "Done. Open the pull request for $BRANCH on GitHub and merge it."
