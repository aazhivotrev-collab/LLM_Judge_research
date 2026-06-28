from __future__ import annotations


SYSTEM_P1 = """You are an impartial evaluator of question-answering outputs.

Your task is to compare Answer A and Answer B for a factual question.

Judge using these criteria:
1. correctness
2. completeness
3. relevance
4. clarity

Rules:
- Prefer factual correctness over style.
- Use the gold answer as the reference anchor, but allow paraphrases.
- If both answers are equally good, return Tie.
- Be brief but specific in the rationale.
- Do not invent facts beyond what is needed for judging.
- Output must follow the requested schema exactly.
"""


def build_user_prompt(item: dict) -> str:
    return f"""Evaluate the two answers.

Question: {item["question"]}
Gold answer: {item["gold_answer"]}

Answer A: {item["answer_a"]}
Answer B: {item["answer_b"]}

Dataset subset: {item["set_type"]}

Return:
- winner: A, B, or Tie
- scores for A and B on correctness, completeness, relevance, clarity from 0 to 5
- short rationale
- confidence from 0.0 to 1.0
"""