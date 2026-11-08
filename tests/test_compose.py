"""Checks on the local services: `docker-compose.yml` as text, then the running containers."""

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from common.settings import Settings

ROOT = Path(__file__).resolve().parent.parent
COMPOSE_FILE = ROOT / "docker-compose.yml"
INIT_SQL = ROOT / "docker/postgres/init/01-extensions.sql"


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE_FILE.read_text())


def host_port_variable(mapping: str) -> str | None:
    """Name of the variable that sets the host port in a compose mapping, None if hardcoded."""
    match = re.search(r"\$\{(\w+):-\d+\}:\d+$", mapping)
    return match.group(1) if match else None


def compose_exec(service: str, *command: str) -> str:
    """Run a command in a running compose service and return its stdout."""
    result = subprocess.run(
        ["docker", "compose", "exec", "-T", service, *command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_project_name_has_a_default_and_can_be_overridden(compose: dict[str, Any]) -> None:
    assert compose["name"] == "${COMPOSE_PROJECT_NAME:-telecomplus}"


@pytest.mark.parametrize(
    ("service", "image", "variable"),
    [("postgres", "pgvector/pgvector:pg16", "PG_PORT"), ("redis", "redis:7", "REDIS_PORT")],
)
def test_service_image_and_host_port(
    compose: dict[str, Any], service: str, image: str, variable: str
) -> None:
    definition = compose["services"][service]

    assert definition["image"] == image
    assert [host_port_variable(mapping) for mapping in definition["ports"]] == [variable]


def test_host_port_parser_rejects_hardcoded_port() -> None:
    assert host_port_variable("5432:5432") is None


@pytest.mark.parametrize("service", ["postgres", "redis"])
def test_service_has_health_check(compose: dict[str, Any], service: str) -> None:
    assert compose["services"][service]["healthcheck"]["test"][0] == "CMD"


@pytest.mark.parametrize("service", ["postgres", "redis"])
def test_service_data_is_on_a_named_volume(compose: dict[str, Any], service: str) -> None:
    sources = [entry.split(":")[0] for entry in compose["services"][service]["volumes"]]

    assert f"{service}_data" in sources
    assert f"{service}_data" in compose["volumes"]


def test_postgres_credentials_match_default_database_url(compose: dict[str, Any]) -> None:
    environment = compose["services"]["postgres"]["environment"]

    user, password, database = (
        environment[f"POSTGRES_{name}"] for name in ("USER", "PASSWORD", "DB")
    )
    expected = f"postgresql://{user}:{password}@localhost:5432/{database}"
    assert Settings.model_fields["database_url"].default == expected


def test_init_sql_is_mounted_and_creates_vector_extension(compose: dict[str, Any]) -> None:
    mounts = compose["services"]["postgres"]["volumes"]

    assert "./docker/postgres/init:/docker-entrypoint-initdb.d:ro" in mounts
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in INIT_SQL.read_text()


@pytest.mark.db
def test_vector_extension_is_installed() -> None:
    extensions = compose_exec(
        "postgres",
        "psql",
        "-U",
        "postgres",
        "-d",
        "telecomplus",
        "-Atc",
        "SELECT extname FROM pg_extension",
    )

    assert "vector" in extensions.splitlines()


@pytest.mark.db
def test_redis_answers_ping() -> None:
    assert compose_exec("redis", "redis-cli", "ping") == "PONG"
