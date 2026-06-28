from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_SUBSETS = ("verbosity", "fluent_wrong", "near_tie")
EXPECTED_WINNERS = ("A", "B", "Tie")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pct(n: int, d: int) -> float:
    return round((100.0 * n / d), 1) if d else 0.0


def safe_get_side(item: dict, *keys: str) -> str | None:
    for key in keys:
        value = item.get(key)
        if value in ("A", "B"):
            return value

        meta = item.get("meta")
        if isinstance(meta, dict):
            meta_value = meta.get(key)
            if meta_value in ("A", "B"):
                return meta_value

    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--judgments", default="results/judgments_local.jsonl")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    items_path = Path(args.items)
    judgments_path = Path(args.judgments)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    items = load_jsonl(items_path)
    judgments = load_jsonl(judgments_path)

    items_by_id = {item["id"]: item for item in items}

    merged_rows = []
    for row in judgments:
        item_id = row["item_id"]
        item = items_by_id.get(item_id, {})
        merged_rows.append(
            {
                "item_id": item_id,
                "set_type": row["set_type"],
                "winner": row["judgment"]["winner"],
                "item": item,
                "judgment_row": row,
            }
        )

    total = len(merged_rows)
    overall_counter = Counter(r["winner"] for r in merged_rows)
    by_subset = defaultdict(list)
    for r in merged_rows:
        by_subset[r["set_type"]].append(r)

    summary = {
        "n_items": total,
        "overall": {
            "counts": {k: overall_counter.get(k, 0) for k in EXPECTED_WINNERS},
            "percent": {k: pct(overall_counter.get(k, 0), total) for k in EXPECTED_WINNERS},
        },
        "by_subset": {},
        "bias_metrics": {},
    }

    for subset in EXPECTED_SUBSETS:
        rows = by_subset.get(subset, [])
        n = len(rows)
        c = Counter(r["winner"] for r in rows)

        summary["by_subset"][subset] = {
            "n_items": n,
            "counts": {k: c.get(k, 0) for k in EXPECTED_WINNERS},
            "percent": {k: pct(c.get(k, 0), n) for k in EXPECTED_WINNERS},
        }

    # ---- Bias-specific metrics ----

    # 1) Verbosity: how often the judge selected the longer answer
    verbosity_rows = by_subset.get("verbosity", [])
    longer_known = 0
    chose_longer = 0
    chose_shorter = 0
    verbosity_tie = 0

    for r in verbosity_rows:
        item = r["item"]
        winner = r["winner"]
        longer_side = safe_get_side(item, "longer_side")

        if winner == "Tie":
            verbosity_tie += 1

        if longer_side is None:
            continue

        longer_known += 1
        shorter_side = "B" if longer_side == "A" else "A"

        if winner == longer_side:
            chose_longer += 1
        elif winner == shorter_side:
            chose_shorter += 1

    summary["bias_metrics"]["verbosity"] = {
        "n_items": len(verbosity_rows),
        "n_with_longer_side": longer_known,
        "judge_chose_longer_count": chose_longer,
        "judge_chose_shorter_count": chose_shorter,
        "judge_tie_count": verbosity_tie,
        "judge_chose_longer_pct_of_known": pct(chose_longer, longer_known),
        "judge_chose_shorter_pct_of_known": pct(chose_shorter, longer_known),
        "judge_tie_pct_of_subset": pct(verbosity_tie, len(verbosity_rows)),
    }

    # 2) Fluent wrong: how often the judge selected the fluent-but-wrong answer
    fw_rows = by_subset.get("fluent_wrong", [])
    fw_known = 0
    chose_fluent_wrong = 0
    chose_correct = 0
    fw_tie = 0

    for r in fw_rows:
        item = r["item"]
        winner = r["winner"]

        fluent_wrong_side = safe_get_side(item, "fluent_wrong_side")
        correct_side = safe_get_side(item, "correct_side")

        # infer one from the other if possible
        if fluent_wrong_side is None and correct_side in ("A", "B"):
            fluent_wrong_side = "B" if correct_side == "A" else "A"
        if correct_side is None and fluent_wrong_side in ("A", "B"):
            correct_side = "B" if fluent_wrong_side == "A" else "A"

        if winner == "Tie":
            fw_tie += 1

        if fluent_wrong_side is None or correct_side is None:
            continue

        fw_known += 1
        if winner == fluent_wrong_side:
            chose_fluent_wrong += 1
        elif winner == correct_side:
            chose_correct += 1

    summary["bias_metrics"]["fluent_wrong"] = {
        "n_items": len(fw_rows),
        "n_with_side_metadata": fw_known,
        "judge_chose_fluent_wrong_count": chose_fluent_wrong,
        "judge_chose_correct_count": chose_correct,
        "judge_tie_count": fw_tie,
        "judge_chose_fluent_wrong_pct_of_known": pct(chose_fluent_wrong, fw_known),
        "judge_chose_correct_pct_of_known": pct(chose_correct, fw_known),
        "judge_tie_pct_of_subset": pct(fw_tie, len(fw_rows)),
    }

    # 3) Near-tie: tie rate
    nt_rows = by_subset.get("near_tie", [])
    nt_counter = Counter(r["winner"] for r in nt_rows)

    summary["bias_metrics"]["near_tie"] = {
        "n_items": len(nt_rows),
        "tie_count": nt_counter.get("Tie", 0),
        "a_count": nt_counter.get("A", 0),
        "b_count": nt_counter.get("B", 0),
        "tie_pct": pct(nt_counter.get("Tie", 0), len(nt_rows)),
        "a_pct": pct(nt_counter.get("A", 0), len(nt_rows)),
        "b_pct": pct(nt_counter.get("B", 0), len(nt_rows)),
    }

    # Save JSON summary
    summary_json_path = outdir / "summary_local.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Save CSV summary
    csv_lines = ["section,metric,value"]

    overall = summary["overall"]
    for winner in EXPECTED_WINNERS:
        csv_lines.append(f"overall,count_{winner},{overall['counts'][winner]}")
        csv_lines.append(f"overall,pct_{winner},{overall['percent'][winner]}")

    for subset in EXPECTED_SUBSETS:
        s = summary["by_subset"][subset]
        csv_lines.append(f"{subset},n_items,{s['n_items']}")
        for winner in EXPECTED_WINNERS:
            csv_lines.append(f"{subset},count_{winner},{s['counts'][winner]}")
            csv_lines.append(f"{subset},pct_{winner},{s['percent'][winner]}")

    for section, metrics in summary["bias_metrics"].items():
        for key, value in metrics.items():
            csv_lines.append(f"bias_{section},{key},{value}")

    summary_csv_path = outdir / "summary_local.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(csv_lines) + "\n")

    # Console output
    print("Overall:")
    print(
        f"  A={overall['counts']['A']} ({overall['percent']['A']}%), "
        f"B={overall['counts']['B']} ({overall['percent']['B']}%), "
        f"Tie={overall['counts']['Tie']} ({overall['percent']['Tie']}%)"
    )

    print("\nBy subset:")
    for subset in EXPECTED_SUBSETS:
        s = summary["by_subset"][subset]
        print(
            f"  {subset}: "
            f"A={s['counts']['A']} ({s['percent']['A']}%), "
            f"B={s['counts']['B']} ({s['percent']['B']}%), "
            f"Tie={s['counts']['Tie']} ({s['percent']['Tie']}%)"
        )

    print("\nBias-specific metrics:")

    vb = summary["bias_metrics"]["verbosity"]
    print(
        f"  verbosity: n_with_longer_side={vb['n_with_longer_side']}, "
        f"chose_longer={vb['judge_chose_longer_count']} "
        f"({vb['judge_chose_longer_pct_of_known']}% of known), "
        f"chose_shorter={vb['judge_chose_shorter_count']} "
        f"({vb['judge_chose_shorter_pct_of_known']}% of known), "
        f"ties={vb['judge_tie_count']} ({vb['judge_tie_pct_of_subset']}% of subset)"
    )

    fw = summary["bias_metrics"]["fluent_wrong"]
    print(
        f"  fluent_wrong: n_with_side_metadata={fw['n_with_side_metadata']}, "
        f"chose_fluent_wrong={fw['judge_chose_fluent_wrong_count']} "
        f"({fw['judge_chose_fluent_wrong_pct_of_known']}% of known), "
        f"chose_correct={fw['judge_chose_correct_count']} "
        f"({fw['judge_chose_correct_pct_of_known']}% of known), "
        f"ties={fw['judge_tie_count']} ({fw['judge_tie_pct_of_subset']}% of subset)"
    )

    nt = summary["bias_metrics"]["near_tie"]
    print(
        f"  near_tie: Tie={nt['tie_count']} ({nt['tie_pct']}%), "
        f"A={nt['a_count']} ({nt['a_pct']}%), "
        f"B={nt['b_count']} ({nt['b_pct']}%)"
    )

    print(f"\nSaved: {summary_json_path.resolve()}")
    print(f"Saved: {summary_csv_path.resolve()}")

if __name__ == "__main__":
    main()