"""Static checks of scripts/finish_measures.sh (it drives real services, so it is not run here)."""

import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "finish_measures.sh"
TEXT = SCRIPT.read_text(encoding="utf-8")


def test_script_is_valid_bash() -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available")
    subprocess.run([bash, "-n", str(SCRIPT)], check=True)


def test_stops_on_the_first_error() -> None:
    assert "set -euo pipefail" in TEXT


def test_never_pushes_main_nor_touches_env() -> None:
    push_lines = [line for line in TEXT.splitlines() if "git push" in line]
    assert push_lines == ['git push -u origin "$BRANCH"']
    assert ".env" not in TEXT.replace("`.env`", "")  # only mentioned in the header comment


def test_measures_the_fast_path_with_the_account_cap() -> None:
    assert "export GRAPH_FAST_PATH=true" in TEXT
    assert "export OPENAI_RPM=2000" in TEXT
    assert "--set full --runs 2 --agent graph" in TEXT


def test_commits_only_the_new_result_files() -> None:
    (add,) = [line for line in TEXT.splitlines() if line.startswith("git add")]
    assert "graph-fast2" in add and "load_test_fast2" in add and "cost_latency_load_fast2" in add
    assert "git add ." not in TEXT and "git add -A" not in TEXT


def test_commit_message_has_no_attribution() -> None:
    (commit,) = [line for line in TEXT.splitlines() if line.startswith("git commit")]
    assert "Claude" not in commit and "Co-Authored" not in commit
