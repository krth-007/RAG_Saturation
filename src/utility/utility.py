from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..data.schema import QueryExample, RetrievedDocument
from ..features.feature_extractor import supporting_fact_recall
from ..utils import f1_score


@dataclass
class UtilityConfig:
    mode: str = "answer_f1"
    weight_fact_recall: float = 0.85
    weight_similarity: float = 0.15
    saturation_threshold: float = 0.01
    saturation_patience: int = 2


def evidence_utility(example: QueryExample, retrieved: Sequence[RetrievedDocument], cfg: UtilityConfig) -> float:
    if not retrieved:
        return 0.0
    fact = supporting_fact_recall(example, retrieved)
    mean_score = sum(max(0.0, r.score) for r in retrieved) / len(retrieved)
    return float(cfg.weight_fact_recall * fact + cfg.weight_similarity * mean_score)


def answer_utility(answer: str, reference: str) -> float:
    return float(f1_score(answer, reference))


def compute_utility(
    example: QueryExample,
    retrieved: Sequence[RetrievedDocument],
    generator=None,
    config: UtilityConfig | None = None,
) -> float:
    cfg = config or UtilityConfig()
    if cfg.mode == "evidence":
        return evidence_utility(example, retrieved, cfg)
    if cfg.mode == "answer_f1":
        if generator is None:
            raise ValueError("Answer-F1 utility requires a generator.")
        answer = generator.generate(example.question, [r.document for r in retrieved])
        return answer_utility(answer, example.answer)
    raise ValueError(f"Unknown utility mode: {cfg.mode}")
