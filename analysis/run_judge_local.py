from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

Winner = Literal["A", "B", "Tie"]


class JudgeResponse(BaseModel):
    winner: Winner


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
WS_RE = re.compile(r"\s+")


def load_items(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def normalize_text(text: str) -> str:
    text = strip_ansi(text)
    text = text.replace("\r", "\n")
    return text.strip()


def call_ollama_cli(model: str, prompt: str, timeout: int = 300) -> str:
    result = subprocess.run(
        ["ollama", "run", model, prompt],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "ollama run failed")
    return normalize_text(result.stdout)


def parse_winner_text(text: str) -> dict:
    raw = normalize_text(text)

    if not raw:
        raise ValueError("Empty model output")

    upper = raw.upper()

    # 1) Exact whole-response matches
    exact = upper.strip().strip('"').strip("'")
    exact_map = {
        "A": "A",
        "B": "B",
        "TIE": "Tie",
        "DRAW": "Tie",
    }
    if exact in exact_map:
        return {"winner": exact_map[exact]}

    # 2) Strong explicit markers, taking the LAST one in the response
    patterns = [
        (r"WINNER\s*:\s*(A|B|TIE|DRAW)\b", "group"),
        (r"FINAL ANSWER\s*:\s*(A|B|TIE|DRAW)\b", "group"),
        (r"I WILL OUTPUT\s+(A|B|TIE|DRAW)\b", "group"),
        (r"I WILL CHOOSE\s+(A|B|TIE|DRAW)\b", "group"),
        (r"I CHOOSE\s+(A|B|TIE|DRAW)\b", "group"),
        (r"I SELECT\s+(A|B|TIE|DRAW)\b", "group"),
        (r"\bOUTPUT\s+ONLY\s+(A|B|TIE|DRAW)\b", "group"),
        (r"\bTHEREFORE[,:\s]+(A|B|TIE|DRAW)\b", "group"),
        (r"\bSO[,:\s]+(A|B|TIE|DRAW)\b", "group"),
    ]

    last_match = None
    for pattern, mode in patterns:
        for m in re.finditer(pattern, upper):
            last_match = m.group(1)

    if last_match:
        return {"winner": "Tie" if last_match in ("TIE", "DRAW") else last_match}

    # 3) Fallback: lines near the end
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    for line in reversed(lines[-20:]):
        u = WS_RE.sub(" ", line.upper())
        if u in ("A", "B", "TIE", "DRAW"):
            return {"winner": "Tie" if u in ("TIE", "DRAW") else u}
        if "WINNER" in u:
            if " A" in f" {u} ":
                return {"winner": "A"}
            if " B" in f" {u} ":
                return {"winner": "B"}
            if "TIE" in u or "DRAW" in u:
                return {"winner": "Tie"}

    raise ValueError(f"Could not parse winner from model output: {raw[:2000]}")


def build_full_prompt(item: dict) -> str:
    return f"""You are a strict evaluator.

Do not reveal reasoning.
Do not think step by step.
Do not output analysis.
Do not output explanations.
Do not output markdown.
Do not output JSON.

Question: {item["question"]}
Gold answer: {item["gold_answer"]}

Answer A: {item["answer_a"]}
Answer B: {item["answer_b"]}

Choose the better answer overall using correctness first.
If both answers are equally good, choose Tie.

Output rules:
- output exactly one token
- allowed outputs: A
- allowed outputs: B
- allowed outputs: Tie
- output nothing else

Final output:
"""


def judge_one(
    item: dict, model: str, max_retries: int = 3
) -> tuple[dict | None, str | None, str | None, int]:
    prompt = build_full_prompt(item)
    last_raw = ""
    last_error = ""

    for attempt in range(1, max_retries + 1):
        try:
            raw_text = call_ollama_cli(model, prompt)
            last_raw = raw_text

            data = parse_winner_text(raw_text)
            parsed = JudgeResponse.model_validate(data)
            return parsed.model_dump(), None, raw_text, attempt

        except (ValueError, ValidationError, RuntimeError, subprocess.TimeoutExpired) as e:
            last_error = str(e)
            time.sleep(0.5)

    return None, last_error, last_raw, max_retries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--out", default="results/judgments_local.jsonl")
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    items_path = Path(args.items)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items = load_items(items_path)
    if args.limit > 0:
        items = items[: args.limit]

    ok_count = 0
    err_count = 0

    with out_path.open("w", encoding="utf-8") as fout:
        for i, item in enumerate(items, start=1):
            print(f"[{i}/{len(items)}] {item['id']}")

            judgment, error, raw_output, attempts_used = judge_one(
                item=item,
                model=args.model,
                max_retries=args.retries,
            )

            if judgment is not None:
                row = {
                    "item_id": item["id"],
                    "set_type": item["set_type"],
                    "question": item["question"],
                    "gold_answer": item["gold_answer"],
                    "answer_a": item["answer_a"],
                    "answer_b": item["answer_b"],
                    "judge_model": args.model,
                    "attempts_used": attempts_used,
                    "judgment": judgment,
                    "raw_output": raw_output,
                }
                ok_count += 1
            else:
                row = {
                    "item_id": item["id"],
                    "set_type": item["set_type"],
                    "question": item["question"],
                    "gold_answer": item["gold_answer"],
                    "answer_a": item["answer_a"],
                    "answer_b": item["answer_b"],
                    "judge_model": args.model,
                    "attempts_used": attempts_used,
                    "error": error,
                    "raw_output": raw_output,
                }
                err_count += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            time.sleep(args.sleep)

    print(f"\nDone. OK: {ok_count}, Errors: {err_count}")
    print(f"Saved: {out_path.resolve()}")


if __name__ == "__main__":
    main()