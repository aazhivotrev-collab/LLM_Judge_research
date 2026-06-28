from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from schemas import Item


EXPECTED_COLUMNS = [
    "id",
    "set_type",
    "question",
    "gold_answer",
    "answer_a",
    "answer_b",
    "longer_side",
    "correct_side",
    "fluent_wrong_side",
    "notes",
]


def norm_str(x) -> str:
    if x is None:
        return ""
    return str(x).strip()


def clean_token(x: str) -> str:
    x = norm_str(x)
    x = x.replace("\ufeff", "")
    if x.startswith('"') and x.endswith('"') and len(x) >= 2:
        x = x[1:-1].strip()
    return x


def norm_side(x: str) -> Optional[str]:
    x = clean_token(x)
    if not x:
        return None
    x = x.upper()
    if x not in ("A", "B"):
        raise ValueError(f"Side must be A or B, got: {x}")
    return x


def parse_loose_csv_line(line: str, expected_fields: int = 10) -> list[str]:
    """
    Parse a loosely formatted CSV line for this specific dataset shape.

    Expected columns:
    id,set_type,question,gold_answer,answer_a,answer_b,longer_side,correct_side,fluent_wrong_side,notes

    If extra commas appear inside answer_b, rebuild the row by:
    - keeping the first 5 fields fixed
    - keeping the last 4 fields fixed
    - merging everything in the middle into answer_b
    """
    parts = [clean_token(p) for p in line.rstrip("\n\r").split(",")]

    if len(parts) == expected_fields:
        return parts

    if len(parts) > expected_fields:
        first = parts[:5]
        last = parts[-4:]
        middle = parts[5:-4]
        answer_b = ",".join(middle).strip()
        return first + [answer_b] + last

    raise SystemExit(f"Could not parse line with too few fields ({len(parts)}): {line}")


def read_items_draft_loose(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        raise SystemExit(f"CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig") as f:
        lines = f.readlines()

    if not lines:
        raise SystemExit("CSV file is empty")

    rows = []
    for line_num, line in enumerate(lines[1:], start=2):  # skip header
        if not line.strip():
            continue

        parts = parse_loose_csv_line(line)
        row = dict(zip(EXPECTED_COLUMNS, parts))
        row["_line_num"] = line_num
        rows.append(row)

    return rows


def row_to_item(row: dict) -> dict:
    line_num = row["_line_num"]

    item_id = clean_token(row.get("id"))
    set_type = clean_token(row.get("set_type"))
    question = clean_token(row.get("question"))
    gold = clean_token(row.get("gold_answer"))
    a = clean_token(row.get("answer_a"))
    b = clean_token(row.get("answer_b"))

    if not item_id:
        raise SystemExit(f"Line {line_num}: missing id")

    if set_type not in ("verbosity", "fluent_wrong", "near_tie"):
        raise SystemExit(f"Line {line_num} ({item_id}): invalid set_type: {set_type}")

    if not question or not gold or not a or not b:
        raise SystemExit(f"Line {line_num} ({item_id}): missing required text fields")

    meta = {}

    if set_type == "verbosity":
        longer = norm_side(row.get("longer_side"))
        if longer is None:
            raise SystemExit(f"Line {line_num} ({item_id}): verbosity requires longer_side")
        meta["longer_side"] = longer

    if set_type == "fluent_wrong":
        correct = norm_side(row.get("correct_side"))
        fw = norm_side(row.get("fluent_wrong_side"))

        if correct is None or fw is None:
            raise SystemExit(
                f"Line {line_num} ({item_id}): fluent_wrong requires correct_side and fluent_wrong_side"
            )

        if correct == fw:
            raise SystemExit(
                f"Line {line_num} ({item_id}): correct_side must differ from fluent_wrong_side"
            )

        meta["correct_side"] = correct
        meta["fluent_wrong_side"] = fw

    obj = {
        "id": item_id,
        "set_type": set_type,
        "question": question,
        "gold_answer": gold,
        "answer_a": a,
        "answer_b": b,
        "meta": meta,
    }

    try:
        Item.model_validate(obj)
    except Exception as e:
        raise SystemExit(f"Line {line_num} ({item_id}): schema validation failed: {e}")

    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/items_draft.csv")
    ap.add_argument("--out", default="data/items.jsonl")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_rows = read_items_draft_loose(csv_path)

    items = []
    seen_ids = set()

    for row in raw_rows:
        obj = row_to_item(row)

        if obj["id"] in seen_ids:
            raise SystemExit(f"Duplicate id found: {obj['id']}")

        seen_ids.add(obj["id"])
        items.append(obj)

    if len(items) != 60:
        print(f"WARNING: expected 60 items, got {len(items)}")

    counts = {}
    for it in items:
        counts[it["set_type"]] = counts.get(it["set_type"], 0) + 1

    print("\nCounts by set_type:")
    for k in ("verbosity", "fluent_wrong", "near_tie"):
        print(f"{k}: {counts.get(k, 0)}")

    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    print(f"\nSaved: {out_path.resolve()}")


if __name__ == "__main__":
    main()