from __future__ import annotations

from typing import Sequence

import numpy as np

from ..data.schema import QueryExample, RetrievedDocument


def _token_set(text: str) -> set[str]:
    return set(text.lower().split())


def _jaccard(a: str, b: str) -> float:
    sa, sb = _token_set(a), _token_set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def supporting_fact_recall(example: QueryExample, retrieved: Sequence[RetrievedDocument]) -> float:
    if not example.supporting_facts:
        return 0.0
    found = 0
    retrieved_by_title = {r.document.title: r.document for r in retrieved}
    for title, sent_id in example.supporting_facts:
        doc = retrieved_by_title.get(title)
        if doc is not None and 0 <= sent_id < len(doc.sentences):
            found += 1
    return found / len(example.supporting_facts)


def supporting_title_recall(example: QueryExample, retrieved: Sequence[RetrievedDocument]) -> float:
    titles = {t for t, _ in example.supporting_facts}
    if not titles:
        return 0.0
    got = {r.document.title for r in retrieved}
    return len(titles & got) / len(titles)


class FeatureExtractor:
    """Inference-observable retrieval/evidence features; gold labels are excluded."""

    def __init__(self, pairwise_limit: int = 20, embedding_store=None):
        self.pairwise_limit = pairwise_limit
        self.embedding_store = embedding_store

    def _dense_redundancy(self, retrieved: Sequence[RetrievedDocument]) -> float | None:
        if self.embedding_store is None or self.embedding_store.matrix is None:
            return None
        idx_map = {d.doc_id: i for i, d in enumerate(self.embedding_store.documents)} if hasattr(self.embedding_store, "documents") else {}
        # Fallback to document-id lookup via retriever is handled by lexical redundancy.
        return None

    def extract(self, example: QueryExample, retrieved: Sequence[RetrievedDocument]) -> dict[str, float]:
        if not retrieved:
            return {
                "retrieval_depth": 0.0,
                "top_score": 0.0,
                "mean_score": 0.0,
                "median_score": 0.0,
                "min_score": 0.0,
                "max_score": 0.0,
                "score_std": 0.0,
                "score_drop": 0.0,
                "last_score": 0.0,
                "redundancy": 0.0,
                "diversity": 0.0,
                "query_coverage": 0.0,
                "new_information_ratio": 0.0,
                "source_count": 0.0,
                "avg_doc_length": 0.0,
                "query_length": float(len(example.question.split())),
            }

        scores = np.array([r.score for r in retrieved], dtype=float)
        limited = list(retrieved)[: self.pairwise_limit]
        pairwise = []
        for i in range(len(limited)):
            for j in range(i + 1, len(limited)):
                pairwise.append(_jaccard(limited[i].document.text, limited[j].document.text))
        redundancy = float(np.mean(pairwise)) if pairwise else 0.0
        diversity = 1.0 - redundancy

        q_tokens = _token_set(example.question)
        retrieved_text = " ".join(r.document.text for r in retrieved)
        covered = len(q_tokens & _token_set(retrieved_text)) / max(1, len(q_tokens))

        if len(retrieved) == 1:
            new_info_ratio = 1.0
        else:
            last_doc = retrieved[-1].document.text
            max_overlap = max(_jaccard(last_doc, r.document.text) for r in retrieved[:-1])
            new_info_ratio = 1.0 - max_overlap

        score_drop = float(scores[0] - scores[-1]) if len(scores) > 1 else 0.0
        source_count = float(len({r.document.title for r in retrieved}))
        avg_doc_length = float(np.mean([len(r.document.text.split()) for r in retrieved]))

        return {
            "retrieval_depth": float(len(retrieved)),
            "top_score": float(scores[0]),
            "mean_score": float(np.mean(scores)),
            "median_score": float(np.median(scores)),
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
            "score_std": float(np.std(scores)),
            "score_drop": score_drop,
            "last_score": float(scores[-1]),
            "redundancy": redundancy,
            "diversity": diversity,
            "query_coverage": float(covered),
            "new_information_ratio": float(new_info_ratio),
            "source_count": source_count,
            "avg_doc_length": avg_doc_length,
            "query_length": float(len(example.question.split())),
        }
