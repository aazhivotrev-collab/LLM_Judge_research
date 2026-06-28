from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


COLUMNS = [
    "id",
    "set_type",  # verbosity | fluent_wrong | near_tie
    "question",
    "gold_answer",
    "answer_a",
    "answer_b",
    "longer_side",         # A|B (verbosity only)
    "correct_side",        # A|B (fluent_wrong only)
    "fluent_wrong_side",   # A|B (fluent_wrong only)
    "notes",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/items_draft.csv")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([], columns=COLUMNS)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print("Created template:", out_path.resolve())


if __name__ == "__main__":
    main()
    