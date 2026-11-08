"""Check a test set file: `uv run python -m evals.validate <file>`."""

import sys
from collections import Counter
from pathlib import Path

from evals.schema import parse_lines


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m evals.validate <file.jsonl>", file=sys.stderr)
        return 2
    items, errors = parse_lines(Path(argv[0]).read_text(encoding="utf-8"))
    for e in errors:
        print(f"line {e.line}: {e.message}")
    counts = dict(sorted(Counter(i.type for i in items).items()))
    print(f"{len(items)} valid item(s) {counts}, {len(errors)} invalid line(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
