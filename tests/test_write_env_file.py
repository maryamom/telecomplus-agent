import json
import stat
from pathlib import Path

import pytest
import yaml

from scripts import write_env_file as w

TOKENS = json.dumps({"tok-a_1": 1, "tok-b_2": 2})


def test_json_value_with_commas_stays_whole() -> None:
    text = w.env_yaml(
        ["MCP_TOKENS", "API_REQUIRE_TOKEN"], {"MCP_TOKENS": TOKENS, "API_REQUIRE_TOKEN": "true"}
    )
    data = yaml.safe_load(text)
    assert data == {"MCP_TOKENS": TOKENS, "API_REQUIRE_TOKEN": "true"}
    assert json.loads(data["MCP_TOKENS"]) == {"tok-a_1": 1, "tok-b_2": 2}


@pytest.mark.parametrize(
    "value", ["a: b", "x#y", 'quote"d', "multi\nline", "", "postgresql://u:p@h/db?sslmode=require"]
)
def test_awkward_values_round_trip(value: str) -> None:
    assert yaml.safe_load(w.env_yaml(["V"], {"V": value}))["V"] == value


def test_missing_variable_is_empty() -> None:
    assert yaml.safe_load(w.env_yaml(["MODEL_SQL"], {}))["MODEL_SQL"] == ""


@pytest.mark.parametrize("names", [[], ["bad-name"], ["lower"]])
def test_bad_names_are_rejected(names: list[str]) -> None:
    with pytest.raises(ValueError):
        w.env_yaml(names, {})


def test_main_writes_a_private_file_and_prints_no_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MCP_TOKENS", TOKENS)
    out = tmp_path / "env.yaml"
    assert w.main([str(out), "MCP_TOKENS"]) == 0
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    printed = capsys.readouterr()
    assert "tok-a_1" not in printed.out + printed.err
    assert yaml.safe_load(out.read_text())["MCP_TOKENS"] == TOKENS


def test_main_usage_error(tmp_path: Path) -> None:
    assert w.main([str(tmp_path / "x.yaml")]) == 2
