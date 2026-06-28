from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm


def extract_gold_answer(rec: dict) -> str:
    """
    TriviaQA has slightly different schemas depending on config.
    We try common fields in a robust way.
    """
    # Common patterns:
    # - rec["answer"]["value"]
    # - rec["answer"]["normalized_value"]
    # - rec["answer"]["aliases"] (list)
    ans = rec.get("answer")
    if isinstance(ans, dict):
        for k in ("value", "normalized_value"):
            v = ans.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        aliases = ans.get("aliases")
        if isinstance(aliases, list) and aliases:
            # join first few aliases for visibility
            return aliases[0].strip() if isinstance(aliases[0], str) else str(aliases[0])
    # fallback
    for k in ("answer", "answers", "gold_answer"):
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/triviaqa_validation.csv")
    ap.add_argument(
        "--config",
        default="rc",
        help="TriviaQA config name. Common: 'rc' (reading comprehension) or 'unfiltered'.",
    )
    ap.add_argument("--limit", type=int, default=0, help="If >0, export only first N records.")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("mandarjoshi/trivia_qa", args.config, split="validation", streaming=True)

    rows = []
    stream = itertools.islice(ds, args.limit) if args.limit > 0 else ds

    for i, rec in enumerate(tqdm(stream, desc="Exporting")):
        q = (rec.get("question") or "").strip()
        gold = extract_gold_answer(rec)
        qid = rec.get("question_id") or rec.get("id") or f"val_{i:06d}"
        rows.append(
            {
                "source_index": i,
                "question_id": qid,
                "question": q,
                "gold_answer": gold,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False, encoding="utf-8")
    print("Saved:", out_path.resolve())
    print("Rows:", len(df))


if __name__ == "__main__":
    main()
    