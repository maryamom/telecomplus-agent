"""Run the Data MCP server: `python -m mcp_server [--transport stdio|http]`."""

import argparse

import uvicorn

from mcp_server import auth
from mcp_server.server import create_server


def build_http_app(tokens: dict[str, int]) -> auth.BearerAuthMiddleware:
    """Streamable HTTP app; one stateless handler per request, so the token decides the customer."""
    if not tokens:
        raise ValueError("MCP_TOKENS is empty: refusing to serve HTTP without any token")
    app = create_server(auth.current_session).streamable_http_app(stateless_http=True)
    return auth.BearerAuthMiddleware(app, tokens)


def main() -> None:
    parser = argparse.ArgumentParser(prog="mcp_server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.transport == "stdio":
        create_server(auth.current_session).run("stdio")
        return
    tokens = auth.parse_tokens(auth.get_auth_settings().mcp_tokens.get_secret_value())
    uvicorn.run(build_http_app(tokens), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
