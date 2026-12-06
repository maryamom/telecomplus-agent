"""Application settings, read from environment variables and an optional `.env` file."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration. Defaults match `.env.example` and the local compose services.

    Fields that can hold credentials use `repr=False` so they never reach logs or traces.
    """

    # `.env` also holds variables owned by other tools (provider keys, compose settings).
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/telecomplus", repr=False
    )
    database_url_ro: str = Field(
        default="postgresql://agent_ro:agent_ro@localhost:5432/telecomplus", repr=False
    )
    redis_url: str = Field(default="redis://localhost:6379/0", repr=False)

    langfuse_public_key: str = ""
    langfuse_secret_key: str = Field(default="", repr=False)
    langfuse_host: str = "https://cloud.langfuse.com"

    model_router: str = "mistral/mistral-small-latest"
    model_synthesizer: str = "mistral/mistral-large-latest"
    # Text-to-SQL generation. Empty: the synthesizer's model. Set it to give SQL a stronger model
    # than the one writing chat answers (query accuracy depends on it more than wording does).
    model_sql: str = ""
    model_judge: str = "groq/openai/gpt-oss-120b"
    model_reviewer: str = "gemini/gemini-flash-latest"
    model_embedding: str = "mistral/mistral-embed"

    mistral_api_key: str = Field(default="", repr=False)
    groq_api_key: str = Field(default="", repr=False)
    gemini_api_key: str = Field(default="", repr=False)
    openai_api_key: str = Field(default="", repr=False)

    # Requests per minute allowed by each provider, kept below the free-tier limits.
    mistral_rpm: int = Field(default=30, gt=0)
    groq_rpm: int = Field(default=30, gt=0)
    gemini_rpm: int = Field(default=10, gt=0)
    openai_rpm: int = Field(default=60, gt=0)

    # Require `Authorization: Bearer <token>` on /chat and /confirm. The token is looked up in
    # MCP_TOKENS and must belong to the customer named in the request. Off for local runs and the
    # evaluation; ON for any deployment reachable from the network (see docs/deploy.md).
    api_require_token: bool = False

    # Latency "fast path" of the supervisor graph (off by default, the measured 2026-12-06 setup):
    # the input guard runs at the same time as the first routing call instead of before it, and
    # once the routed specialists have answered without error the graph writes the answer
    # directly instead of asking the router a second time. Same models, same guards.
    graph_fast_path: bool = False

    # Query embeddings kept in memory (least recently used dropped first); 0 turns it off.
    # A cached vector is the one the provider returned for the same text and model, so search
    # results are unchanged; only the provider call is saved.
    embedding_cache_size: int = Field(default=1024, ge=0)

    # Defaults wait about two minutes in total, longer than a per-minute limit window.
    llm_max_retries: int = Field(default=6, ge=0)
    llm_backoff_seconds: float = Field(default=2.0, gt=0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
