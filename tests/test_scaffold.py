"""Checks that the project skeleton is in place: packages, pytest markers, env template."""

import importlib
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

PACKAGES = [
    "common",
    "data",
    "sql_engine",
    "mcp_server",
    "agent",
    "agent.agents",
    "agent.guardrails",
    "api",
    "ui",
    "evals",
    "scripts",
    "tests",
]

ENV_VARIABLES = [
    "MODEL_ROUTER",
    "MODEL_SYNTHESIZER",
    "MODEL_JUDGE",
    "MODEL_REVIEWER",
    "MODEL_EMBEDDING",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "DATABASE_URL",
    "DATABASE_URL_RO",
    "REDIS_URL",
]


def env_example_names(text: str) -> set[str]:
    """Variable names defined in a .env-style text, ignoring comments and blank lines."""
    names = set()
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            names.add(line.split("=", 1)[0].strip())
    return names


@pytest.mark.parametrize("name", PACKAGES)
def test_package_imports(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_unknown_package_does_not_import() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("telecomplus_does_not_exist")


def test_pytest_markers_declared() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    markers = config["tool"]["pytest"]["ini_options"]["markers"]
    declared = {marker.split(":", 1)[0].strip() for marker in markers}
    assert {"db", "llm"} <= declared


def test_env_example_keeps_required_variables() -> None:
    names = env_example_names((ROOT / ".env.example").read_text())
    missing = [name for name in ENV_VARIABLES if name not in names]
    assert missing == []


def test_env_example_parser_ignores_comments() -> None:
    names = env_example_names("# MODEL_ROUTER=x\n\nREDIS_URL=redis://x\n")
    assert names == {"REDIS_URL"}
