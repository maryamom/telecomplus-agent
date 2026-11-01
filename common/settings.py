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
    model_judge: str = "groq/openai/gpt-oss-120b"
    model_reviewer: str = "gemini/gemini-flash-latest"
    model_embedding: str = "mistral/mistral-embed"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
