from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from common.settings import Settings, get_settings


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """Run from an empty directory (no `.env`) with no settings variable set."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


@pytest.mark.usefixtures("clean_env")
def test_defaults_load_without_env_file() -> None:
    settings = Settings()

    assert settings.database_url == "postgresql://postgres:postgres@localhost:5432/telecomplus"
    assert settings.database_url_ro == "postgresql://agent_ro:agent_ro@localhost:5432/telecomplus"
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.langfuse_public_key == ""
    assert settings.langfuse_secret_key == ""
    assert settings.langfuse_host == "https://cloud.langfuse.com"
    assert settings.model_router == "mistral/mistral-small-latest"
    assert settings.model_synthesizer == "mistral/mistral-large-latest"
    assert settings.model_judge == "groq/openai/gpt-oss-120b"
    assert settings.model_reviewer == "gemini/gemini-flash-latest"
    assert settings.model_embedding == "mistral/mistral-embed"


@pytest.mark.usefixtures("clean_env")
def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL_RO", "postgresql://agent_ro:x@db:5433/telecomplus")
    monkeypatch.setenv("MODEL_JUDGE", "groq/other-model")

    settings = Settings()

    assert settings.database_url_ro == "postgresql://agent_ro:x@db:5433/telecomplus"
    assert settings.model_judge == "groq/other-model"


def test_env_file_is_read_and_unknown_variables_are_ignored(clean_env: Path) -> None:
    (clean_env / ".env").write_text("REDIS_URL=redis://cache:6380/1\nPG_PORT=5555\n")

    assert Settings().redis_url == "redis://cache:6380/1"


@pytest.mark.usefixtures("clean_env")
def test_settings_are_immutable() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.redis_url = "redis://elsewhere:6379/0"  # type: ignore[misc]


@pytest.mark.usefixtures("clean_env")
def test_repr_hides_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-very-secret")
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-very-secret")
    monkeypatch.setenv("GROQ_API_KEY", "groq-very-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-very-secret")

    text = repr(Settings())

    assert "very-secret" not in text
    assert "postgres:postgres" not in text


@pytest.mark.usefixtures("clean_env")
def test_get_settings_returns_one_cached_instance() -> None:
    assert get_settings() is get_settings()
