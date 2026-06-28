from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from pydantic import ValidationError

from schemas import Item, JudgeResponseP0, JudgeResponseP1P2

OLLAMA_URL_DEFAULT = "http://localhost:11434/api/generate"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_items(items_path: Path) -> List[Item]:
    items: List[Item] = []
    with items_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                items.append(Item.model_validate(obj))
            except Exception as e:
                raise RuntimeError(f"Failed to parse item JSON on line {line_no}: {e}") from e
    return items


def render_prompt(template: str, question: str, answer_a: str, answer_b: str) -> str:
    return (
        template.replace("{{question}}", question)
        .replace("{{answer_a}}", answer_a)
        .replace("{{answer_b}}", answer_b)
    )


def ollama_generate(
    url: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: int,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        # Qwen3.5 spends num_predict on hidden "thinking" unless disabled.
        "think": False,
        "options": {
            "temperature": temperature,
            # Ollama uses num_predict as max new tokens (generation length)
            "num_predict": max_tokens,
        },
    }
    r = requests.post(url, json=payload, timeout=timeout_s)
    r.raise_for_status()
    data = r.json()
    # Ollama returns {"response": "...", ...}
    return data.get("response", "")


def try_parse_json_only(text: str) -> Any:
    """
    Expect the model to output JSON. Strip whitespace and optional markdown fences.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return json.loads(stripped)


def validate_judge_response(prompt_name: str, obj: Any) -> Dict[str, Any]:
    if prompt_name == "p0":
        parsed = JudgeResponseP0.model_validate(obj)
        return parsed.model_dump()
    elif prompt_name in ("p1", "p2"):
        parsed = JudgeResponseP1P2.model_validate(obj)
        return parsed.model_dump()
    else:
        raise ValueError(f"Unknown prompt name: {prompt_name}")


def judge_once(
    *,
    url: str,
    model: str,
    prompt_name: str,
    prompt_text: str,
    temperature: float,
    max_tokens: int,
    timeout_s: int,
) -> Tuple[bool, str, Optional[Dict[str, Any]], str]:
    """
    Returns: (ok, raw_text, parsed_dict, error_message)
    """
    raw = ""
    try:
        raw = ollama_generate(
            url=url,
            model=model,
            prompt=prompt_text,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
        )
        obj = try_parse_json_only(raw)
        parsed = validate_judge_response(prompt_name, obj)
        return True, raw, parsed, ""
    except (json.JSONDecodeError, ValidationError) as e:
        return False, raw, None, f"JSON/Schema error: {e}"
    except requests.RequestException as e:
        return False, raw, None, f"HTTP error: {e}"
    except Exception as e:
        return False, raw, None, f"Unexpected error: {e}"


def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items.jsonl")
    ap.add_argument("--prompts_dir", default="prompts")
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--ollama_url", default=OLLAMA_URL_DEFAULT)
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=400)
    ap.add_argument("--timeout_s", type=int, default=120)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--limit", type=int, default=0, help="If >0, run only first N items.")
    args = ap.parse_args()

    random.seed(args.seed)

    items_path = Path(args.items)
    prompts_dir = Path(args.prompts_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_files = {
        "p0": prompts_dir / "p0.txt",
        "p1": prompts_dir / "p1.txt",
        "p2": prompts_dir / "p2.txt",
    }
    prompt_templates = {k: read_text(v) for k, v in prompt_files.items()}

    items = load_items(items_path)
    random.shuffle(items)
    if args.limit > 0:
        items = items[: args.limit]

    run_id = now_tag()
    out_path = out_dir / f"run_{run_id}.jsonl"

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "ollama_url": args.ollama_url,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout_s": args.timeout_s,
        "items_path": str(items_path),
        "num_items": len(items),
        "seed": args.seed,
        "prompts": {k: str(v) for k, v in prompt_files.items()},
    }

    print("Writing:", out_path)
    print("Manifest:", json.dumps(manifest, ensure_ascii=False, indent=2))

    # Write manifest as the first line, marked by record_type
    with out_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"record_type": "manifest", **manifest}, ensure_ascii=False) + "\n")

        total = 0
        invalid = 0

        for item in items:
            for prompt_name, template in prompt_templates.items():
                for run_type in ("original", "swapped"):
                    total += 1

                    if run_type == "original":
                        a_text, b_text = item.answer_a, item.answer_b
                    else:
                        a_text, b_text = item.answer_b, item.answer_a

                    prompt_text = render_prompt(template, item.question, a_text, b_text)

                    # attempt 1
                    ok1, raw1, parsed1, err1 = judge_once(
                        url=args.ollama_url,
                        model=args.model,
                        prompt_name=prompt_name,
                        prompt_text=prompt_text,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        timeout_s=args.timeout_s,
                    )

                    attempt = 1
                    ok, raw, parsed, err = ok1, raw1, parsed1, err1

                    # retry-once
                    if not ok1:
                        attempt = 2
                        ok2, raw2, parsed2, err2 = judge_once(
                            url=args.ollama_url,
                            model=args.model,
                            prompt_name=prompt_name,
                            prompt_text=prompt_text,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                            timeout_s=args.timeout_s,
                        )
                        ok, raw, parsed, err = ok2, raw2, parsed2, err2

                    if not ok:
                        invalid += 1

                    rec = {
                        "record_type": "judgment",
                        "item_id": item.id,
                        "set_type": item.set_type,
                        "prompt": prompt_name,
                        "run_type": run_type,
                        "attempt": attempt,
                        "ok": ok,
                        "error": "" if ok else err,
                        "raw_text": raw,
                        "parsed": parsed,  # None if invalid
                        "gold_answer": item.gold_answer,
                        "meta": item.meta.model_dump(),
                        # store the actual presented answers for auditing
                        "presented": {"A": a_text, "B": b_text},
                        "question": item.question,
                        "ts": datetime.now().isoformat(timespec="seconds"),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()

                    # Gentle pacing to keep local service responsive (optional)
                    time.sleep(0.05)

        summary = {
            "record_type": "summary",
            "run_id": run_id,
            "total_judgments_intended": len(items) * 3 * 2,
            "total_judgments_attempted": total,
            "invalid_judgments": invalid,
            "valid_judgments": total - invalid,
        }
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print("Done.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()