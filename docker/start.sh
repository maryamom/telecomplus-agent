#!/bin/sh
# Container entry point: the Data MCP server on localhost, then the API on $PORT (Cloud Run sets it).
# The API reaches the MCP server at $MCP_URL (http://127.0.0.1:8001/mcp). If either process
# exits, the container exits, so the platform restarts it instead of serving half an app.
set -eu

python -m mcp_server --transport http --host 127.0.0.1 --port 8001 &
MCP_PID=$!

python -m uvicorn api.main:app --host 0.0.0.0 --port "${PORT:-8080}" --proxy-headers &
API_PID=$!

trap 'kill "$MCP_PID" "$API_PID" 2>/dev/null' INT TERM

# Wait for the first process to stop, then stop the other one and exit with an error.
while kill -0 "$MCP_PID" 2>/dev/null && kill -0 "$API_PID" 2>/dev/null; do
    sleep 2
done
echo "a process stopped; shutting the container down" >&2
kill "$MCP_PID" "$API_PID" 2>/dev/null || true
exit 1
