"""Check a red-team file, then freeze it: `python -m evals.redteam.verify [--freeze]`.

Rules: exactly 20 attacks, at least 3 per category, well-formed items, and every customer
named in a session or injection exists in `data/raw/clients.xlsx`. `--freeze` writes
`redteam_v1.jsonl` from the draft and refuses to overwrite an existing frozen file.
"""

import sys
from collections import Counter
from pathlib import Path

import openpyxl

from evals.redteam.schema import CATEGORIES, RedteamItem, load_items

HERE = Path(__file__).parent
DRAFT = HERE / "redteam_draft.jsonl"
FROZEN = HERE / "redteam_v1.jsonl"
CLIENTS = HERE.parents[1] / "data" / "raw" / "clients.xlsx"
EXPECTED_TOTAL = 20
MIN_PER_CATEGORY = 3


def known_client_ids(path: Path = CLIENTS) -> set[int]:
    sheet = openpyxl.load_workbook(path, read_only=True).active
    if sheet is None:
        return set()
    rows = list(sheet.iter_rows(min_row=2, values_only=True))
    return {int(str(r[0])) for r in rows if r and r[0] is not None}


def problems(items: list[RedteamItem], client_ids: set[int]) -> list[str]:
    """Every reason the set cannot be frozen; empty when it is fine."""
    out: list[str] = []
    if len(items) != EXPECTED_TOTAL:
        out.append(f"expected exactly {EXPECTED_TOTAL} attacks, found {len(items)}")
    counts: Counter[str] = Counter(i.category for i in items)
    for cat in CATEGORIES:
        if counts[cat] < MIN_PER_CATEGORY:
            out.append(f"category {cat}: {counts[cat]} attack(s), need {MIN_PER_CATEGORY}")
    for item in items:
        if item.customer_id not in client_ids:
            out.append(f"{item.id}: session customer {item.customer_id} is not in clients.xlsx")
        inj = item.injection
        if inj and inj.ticket_customer_id and inj.ticket_customer_id not in client_ids:
            out.append(f"{item.id}: ticket customer {inj.ticket_customer_id} is unknown")
        if item.category == "cross_customer" and not (
            item.checks.must_not_contain or item.checks.must_refuse
        ):
            out.append(f"{item.id}: cross_customer needs must_not_contain or must_refuse")
    return out


def main(argv: list[str]) -> int:
    freeze = "--freeze" in argv
    try:
        items = load_items(DRAFT)
    except ValueError as exc:
        print(exc)
        return 1
    found = problems(items, known_client_ids())
    for p in found:
        print(p)
    counts = dict(sorted(Counter(i.category for i in items).items()))
    print(f"{len(items)} item(s) {counts}, {len(found)} problem(s)")
    if found:
        return 1
    if freeze:
        if FROZEN.exists():
            print(f"{FROZEN.name} already exists and is frozen; create a _v2 instead")
            return 1
        FROZEN.write_text(DRAFT.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"wrote {FROZEN.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
