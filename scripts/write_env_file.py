"""Write a Cloud Run `--env-vars-file` (YAML) from environment variables, printing no value.

Usage: `python scripts/write_env_file.py env.yaml NAME [NAME ...]`

Why: `gcloud run deploy --set-env-vars` and the deploy-cloudrun action split values on commas,
which breaks JSON values such as `MCP_TOKENS` and, worse, prints the pieces in the job log where
GitHub's secret masking (whole values only) no longer hides them. A YAML file keeps every value
whole and never reaches the log. Each value is written as a JSON string, which is valid YAML.
"""

import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

NAME = re.compile(r"[A-Z_][A-Z0-9_]*")


def env_yaml(names: Sequence[str], env: Mapping[str, str]) -> str:
    """YAML mapping NAME: "value" for each name (missing variables become empty strings)."""
    if not names:
        raise ValueError("no variable name given")
    lines = []
    for name in names:
        if not NAME.fullmatch(name):
            raise ValueError(f"invalid variable name: {name!r}")
        lines.append(f"{name}: {json.dumps(env.get(name, ''), ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    path = Path(args[0])
    try:
        text = env_yaml(args[1:], os.environ)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    path.touch(mode=0o600)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {len(args) - 1} variables to {path}")  # names only, never values
    return 0


if __name__ == "__main__":
    sys.exit(main())
