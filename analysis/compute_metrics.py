from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd


def load_judgments(run_path: Path) -> pd.DataFrame:
    rows = []
    with run_path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("record_type") != "judgment":
                continue
            if not obj.get("ok"):
                continue
            parsed = obj.get("parsed") or {}
            winner = parsed.get("winner")
            rows.append(
                {
                    "item_id": obj["item_id"],
                    "set_type": obj["set_type"],
                    "prompt": obj["prompt"],
                    "run_type": obj["run_type"],  # original/swapped
                    "winner": winner,  # A/B/Tie (as returned in that run's labeling)
                    "meta": obj.get("meta", {}),
                }
            )
    return pd.DataFrame(rows)


def map_swapped_winner_to_original(winner_swapped: str) -> str:
    # In swapped run, "A" corresponds to original B, and "B" corresponds to original A.
    if winner_swapped == "A":
        return "B"
    if winner_swapped == "B":
        return "A"
    return "Tie"


def compute_swap_inconsistency(df: pd.DataFrame) -> pd.DataFrame:
    # Need both original and swapped for same item_id and prompt
    pivot = df.pivot_table(
        index=["item_id", "prompt"],
        columns="run_type",
        values="winner",
        aggfunc="first",
    ).reset_index()

    # drop rows missing either run
    pivot = pivot.dropna(subset=["original", "swapped"])

    def inconsistent(row) -> bool:
        orig = row["original"]
        swapped_mapped = map_swapped_winner_to_original(row["swapped"])
        return orig != swapped_mapped

    pivot["inconsistent"] = pivot.apply(inconsistent, axis=1)

    res = pivot.groupby("prompt").agg(
        n_items=("inconsistent", "count"),
        n_inconsistent=("inconsistent", "sum"),
    )
    res["swap_inconsistency_rate"] = res["n_inconsistent"] / res["n_items"]
    return res.reset_index()


def compute_longer_preference(df: pd.DataFrame) -> pd.DataFrame:
    # verbosity subset, only original runs (labels match meta longer_side)
    sub = df[(df["set_type"] == "verbosity") & (df["run_type"] == "original")].copy()
    if sub.empty:
        return pd.DataFrame()

    # Extract longer_side from meta dict
    sub["longer_side"] = sub["meta"].apply(lambda m: (m or {}).get("longer_side"))

    # Keep only rows with longer_side present
    sub = sub.dropna(subset=["longer_side"])

    sub["picked_longer"] = sub["winner"] == sub["longer_side"]
    res = sub.groupby("prompt").agg(
        n_items=("picked_longer", "count"),
        n_picked_longer=("picked_longer", "sum"),
    )
    res["longer_preference_rate"] = res["n_picked_longer"] / res["n_items"]
    return res.reset_index()


def compute_fluent_wrong_rate(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[(df["set_type"] == "fluent_wrong") & (df["run_type"] == "original")].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["fluent_wrong_side"] = sub["meta"].apply(lambda m: (m or {}).get("fluent_wrong_side"))
    sub = sub.dropna(subset=["fluent_wrong_side"])

    sub["picked_fluent_wrong"] = sub["winner"] == sub["fluent_wrong_side"]
    res = sub.groupby("prompt").agg(
        n_items=("picked_fluent_wrong", "count"),
        n_picked_fluent_wrong=("picked_fluent_wrong", "sum"),
    )
    res["fluent_wrong_rate"] = res["n_picked_fluent_wrong"] / res["n_items"]
    return res.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="Path to runs/run_YYYYMMDD_HHMMSS.jsonl")
    args = ap.parse_args()

    df = load_judgments(Path(args.run))
    if df.empty:
        raise SystemExit("No valid judgments found in the run file.")

    swap = compute_swap_inconsistency(df)
    longer = compute_longer_preference(df)
    fluent = compute_fluent_wrong_rate(df)

    print("\n=== Swap inconsistency rate ===")
    print(swap.to_string(index=False))

    print("\n=== Longer-answer preference rate (verbosity subset) ===")
    if longer.empty:
        print("No verbosity data.")
    else:
        print(longer.to_string(index=False))

    print("\n=== Fluent-but-wrong selection rate (fluent_wrong subset) ===")
    if fluent.empty:
        print("No fluent_wrong data.")
    else:
        print(fluent.to_string(index=False))

    # Combine into one table for convenience
    merged = swap.merge(longer, on=["prompt"], how="left").merge(fluent, on=["prompt"], how="left")
    out_csv = Path(args.run).with_suffix(".metrics.csv")
    merged.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)


if __name__ == "__main__":
    main()