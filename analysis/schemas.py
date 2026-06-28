from __future__ import annotations

from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field, conint, confloat


Winner = Literal["A", "B", "Tie"]


class RubricScores(BaseModel):
    correctness: conint(ge=0, le=5)
    completeness: conint(ge=0, le=5)
    relevance: conint(ge=0, le=5)
    clarity: conint(ge=0, le=5)


class JudgeResponseP0(BaseModel):
    winner: Winner
    rationale: str = Field(min_length=1)
    confidence: confloat(ge=0.0, le=1.0)


class JudgeResponseP1P2(BaseModel):
    winner: Winner
    scores: Dict[Literal["A", "B"], RubricScores]
    rationale: str = Field(min_length=1)
    confidence: confloat(ge=0.0, le=1.0)


class ItemMeta(BaseModel):
    # Present only for certain subsets; keep optional
    longer_side: Optional[Literal["A", "B"]] = None
    correct_side: Optional[Literal["A", "B"]] = None
    fluent_wrong_side: Optional[Literal["A", "B"]] = None


class Item(BaseModel):
    id: str
    set_type: Literal["verbosity", "fluent_wrong", "near_tie"]
    question: str
    gold_answer: str
    answer_a: str
    answer_b: str
    meta: ItemMeta = Field(default_factory=ItemMeta)