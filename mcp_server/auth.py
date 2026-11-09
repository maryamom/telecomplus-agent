"""Bearer-token authentication for the HTTP transport.

Tokens live in settings (`MCP_TOKENS`, a JSON object `{"token": customer_id}`); the customer id of a
request is the one mapped to its token, and no tool argument can change it.
"""

import hmac
import json
from collections.abc import Awaitable, Callable, MutableMapping
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from common.contracts import Session

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_current: ContextVar[Session | None] = ContextVar("mcp_session", default=None)


class AuthSettings(BaseSettings):
    """MCP server credentials, read from the environment."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    # JSON object mapping each bearer token to the customer id it acts for.
    mcp_tokens: SecretStr = Field(default=SecretStr("{}"))
    # Customer id used by the local stdio transport, where there is no token.
    mcp_stdio_customer_id: int | None = Field(default=None, gt=0)


@lru_cache
def get_auth_settings() -> AuthSettings:
    return AuthSettings()


def parse_tokens(raw: str) -> dict[str, int]:
    """Parse the token table. Raises ValueError on anything but `{non-empty token: id > 0}`."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("MCP_TOKENS is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("MCP_TOKENS must be a JSON object")
    tokens: dict[str, int] = {}
    for token, customer_id in data.items():
        valid_id = isinstance(customer_id, int) and not isinstance(customer_id, bool)
        if not token or not valid_id or customer_id <= 0:
            raise ValueError("MCP_TOKENS maps non-empty tokens to positive integer customer ids")
        tokens[token] = customer_id
    return tokens


def session_for_token(header: str | None, tokens: dict[str, int]) -> Session | None:
    """The session for an `Authorization: Bearer <token>` header, or None if it is not valid."""
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        return None
    found: int | None = None
    for known, customer_id in tokens.items():  # compare against every token, in constant time
        if hmac.compare_digest(known.encode(), token.encode()):
            found = customer_id
    return None if found is None else Session(customer_id=found)


def current_session() -> Session:
    """Session of the request being served (HTTP) or of the local operator (stdio)."""
    session = _current.get()
    if session is not None:
        return session
    stdio_id = get_auth_settings().mcp_stdio_customer_id
    if stdio_id is None:
        raise PermissionError("no authenticated session")
    return Session(customer_id=stdio_id)


class BearerAuthMiddleware:
    """ASGI middleware: refuses requests without a valid bearer token with 401."""

    def __init__(self, app: ASGIApp, tokens: dict[str, int]) -> None:
        self.app = app
        self.tokens = tokens

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        session = session_for_token(headers.get("authorization"), self.tokens)
        if session is None:
            body = b'{"error":"invalid or missing bearer token"}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                        (b"www-authenticate", b"Bearer"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        reset = _current.set(session)
        try:
            await self.app(scope, receive, send)
        finally:
            _current.reset(reset)
