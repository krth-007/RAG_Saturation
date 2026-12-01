from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BaselineResult:
    selected_k: int
    stop_reason: str


def fixed_k(max_k: int, k: int) -> BaselineResult:
    return BaselineResult(selected_k=min(k, max_k), stop_reason=f"fixed_k_{k}")


def similarity_threshold(progressive_rankings, threshold: float = 0.55) -> BaselineResult:
    for k, docs in enumerate(progressive_rankings, start=1):
        if k == 1:
            continue
        if docs and docs[-1].score < threshold:
            return BaselineResult(max(1, k - 1), "next_document_similarity_below_threshold")
    return BaselineResult(len(progressive_rankings), "ranking_exhausted")


def answer_stability_stop(generator, example, progressive_rankings, min_k: int = 1) -> BaselineResult:
    previous = None
    for k, docs in enumerate(progressive_rankings, start=1):
        answer = generator.generate(example.question, [r.document for r in docs]).strip().lower()
        if k >= min_k + 1 and previous is not None and answer == previous:
            return BaselineResult(k - 1, "answer_repeated")
        previous = answer
    return BaselineResult(len(progressive_rankings), "ranking_exhausted")


def value_proxy_stop(progressive_rankings, threshold: float = 0.01) -> BaselineResult:
    """Paper-inspired, not a Stop-RAG reproduction.

    Uses retrieval-score increments as a lightweight proxy for the expected value of continuing.
    The official Stop-RAG code should be used for paper-level replication.
    """
    if len(progressive_rankings) <= 1:
        return BaselineResult(len(progressive_rankings), "insufficient_steps")
    prev = progressive_rankings[0][-1].score
    for k, docs in enumerate(progressive_rankings[1:], start=2):
        current = docs[-1].score
        gain = current - prev
        if gain <= threshold:
            return BaselineResult(k - 1, "score_gain_below_threshold")
        prev = current
    return BaselineResult(len(progressive_rankings), "ranking_exhausted")


PAPER_BASELINE_NOTE = (
    "Stop-RAG and TASR are represented locally only by explicitly labelled paper-inspired proxies. "
    "The exact official implementations require their released repositories/configurations and, for Stop-RAG, "
    "substantial compute. Do not report local proxy results as paper reproductions."
)
