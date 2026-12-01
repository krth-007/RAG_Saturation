from __future__ import annotations

from typing import Sequence

from ..data.schema import Document, QueryExample, RetrievedDocument
from .embedding_store import EmbeddingStore


class DenseRetriever:
    """Shared-corpus retriever with an optional HotpotQA-style candidate restriction."""

    def __init__(self, documents: Sequence[Document], embedding_store: EmbeddingStore):
        self.documents = list(documents)
        self.store = embedding_store
        self._doc_index = {d.doc_id: i for i, d in enumerate(self.documents)}
        self._doc_key_index = {(d.title, d.text): i for i, d in enumerate(self.documents)}

    def fit(self) -> None:
        self.store.fit([d.text for d in self.documents])

    def search(self, query: str, k: int) -> list[RetrievedDocument]:
        scores, indices = self.store.search(query, k)
        return [
            RetrievedDocument(
                document=self.documents[int(idx)], score=float(score), rank=rank + 1
            )
            for rank, (score, idx) in enumerate(zip(scores, indices))
        ]

    def search_candidates(
        self, query: str, candidate_documents: Sequence[Document], k: int | None = None
    ) -> list[RetrievedDocument]:
        """Rank only the candidate documents associated with one query.

        This is the cleanest retrieval setup for HotpotQA distractor experiments because
        every example supplies a 10-paragraph candidate pool.
        """
        if not candidate_documents:
            return []
        candidate_indices = []
        for doc in candidate_documents:
            idx = self._doc_index.get(doc.doc_id)
            if idx is None:
                idx = self._doc_key_index.get((doc.title, doc.text))
            if idx is None:
                raise KeyError(f"Candidate document {doc.doc_id!r} is missing from the fitted corpus.")
            candidate_indices.append(idx)
        scores, indices = self.store.score_indices(query, candidate_indices)
        if k is not None:
            k = max(1, min(int(k), len(indices)))
            scores, indices = scores[:k], indices[:k]
        return [
            RetrievedDocument(document=self.documents[int(idx)], score=float(score), rank=rank + 1)
            for rank, (score, idx) in enumerate(zip(scores, indices))
        ]

    def progressive_search(
        self,
        query: str,
        max_k: int,
        candidate_documents: Sequence[Document] | None = None,
    ) -> list[list[RetrievedDocument]]:
        if candidate_documents is None:
            ranking = self.search(query, max_k)
        else:
            ranking = self.search_candidates(query, candidate_documents, max_k)
        return [ranking[:k] for k in range(1, len(ranking) + 1)]
