# Data MCP server

The only door to TelecomPlus data. Tools: `query_data`, `search_faq`, `create_ticket`,
`request_plan_change`, `schedule_callback`. Resources: `telecomplus://schema`, `telecomplus://glossary`.
Prompt: `account_summary`. Write tools only record a `pending` row in `action_requests`.

## Run

- Local, stdio (no token; the customer comes from `MCP_STDIO_CUSTOMER_ID`):
  `uv run python -m mcp_server --transport stdio`
- Deployment, Streamable HTTP at `/mcp`. `MCP_TOKENS` is a JSON object mapping each bearer token to
  the customer id it acts for. The customer id is never a tool argument.
  `MCP_TOKENS='{"<token>": 1}' uv run python -m mcp_server --transport http --port 8001`

## Reuse from another client

`examples/client_demo.py` uses only the official MCP Python SDK (it imports no project code). It
connects over HTTP, lists tools and resources, and calls `search_faq`, `query_data`, `create_ticket`:

```
MCP_URL=http://127.0.0.1:8001/mcp MCP_TOKEN=<token> uv run python mcp_server/examples/client_demo.py \
  | tee results/mcp_reuse_demo.txt
```

## Claude Desktop

Add to `claude_desktop_config.json`. Local stdio:

```json
{
  "mcpServers": {
    "telecomplus": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/telecomplus-agent", "python", "-m", "mcp_server"],
      "env": { "MCP_STDIO_CUSTOMER_ID": "1" }
    }
  }
}
```

A remote server over HTTP, through the `mcp-remote` bridge:

```json
{
  "mcpServers": {
    "telecomplus-remote": {
      "command": "npx",
      "args": [
        "mcp-remote",
        "http://127.0.0.1:8001/mcp",
        "--header",
        "Authorization:${AUTH_HEADER}"
      ],
      "env": { "AUTH_HEADER": "Bearer <token>" }
    }
  }
}
```
