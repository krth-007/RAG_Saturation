from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class EmbeddingStore:
    """Embedding + ANN store.

    Primary research backend: Sentence Transformers + FAISS.
    Development fallback: TF-IDF + sklearn NearestNeighbors.
    """

    def __init__(self, model_name: str, backend: str = "auto", batch_size: int = 32):
        self.model_name = model_name
        self.backend = backend
        self.batch_size = batch_size
        self.model = None
        self.vectorizer = None
        self.matrix: np.ndarray | None = None
        self.index = None
        self.backend_used = None
        self.index_backend_used = None

    @property
    def is_dense(self) -> bool:
        return self.backend_used == "sentence-transformers"

    def fit(self, texts: Sequence[str]) -> None:
        texts = [str(x) for x in texts]
        if not texts:
            raise ValueError("Cannot fit an embedding store on an empty corpus.")

        if self.backend in ("auto", "sentence-transformers"):
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(self.model_name)
                self.matrix = self.model.encode(
                    texts,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=True,
                ).astype("float32")
                self._build_index()
                self.backend_used = "sentence-transformers"
                return
            except Exception as exc:
                if self.backend == "sentence-transformers":
                    raise RuntimeError(
                        "Sentence-Transformer backend is required but unavailable. "
                        "Install requirements_optional.txt and ensure the embedding model "
                        f"'{self.model_name}' can be downloaded/loaded. Original error: {exc}"
                    ) from exc

        if not self.backend in ("auto", "tfidf", "sentence-transformers"):
            raise ValueError(f"Unsupported retrieval backend: {self.backend}")

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_features=100_000, sublinear_tf=True
        )
        self.matrix = normalize(self.vectorizer.fit_transform(texts)).astype("float32").toarray()
        self._build_index()
        self.backend_used = "tfidf-fallback"

    def _build_index(self) -> None:
        if self.matrix is None:
            raise RuntimeError("Call fit() first.")
        try:
            import faiss

            dim = int(self.matrix.shape[1])
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(self.matrix)
            self.index_backend_used = "faiss"
        except Exception:
            from sklearn.neighbors import NearestNeighbors

            nn = NearestNeighbors(metric="cosine", algorithm="brute")
            nn.fit(self.matrix)
            self.index = nn
            self.index_backend_used = "sklearn"

    def encode_query(self, query: str) -> np.ndarray:
        if self.model is not None:
            return self.model.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True
            ).astype("float32")
        if self.vectorizer is None:
            raise RuntimeError("Store is not fitted.")
        return normalize(self.vectorizer.transform([query])).astype("float32").toarray()

    def search(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.matrix is None or self.index is None:
            raise RuntimeError("Store is not fitted.")
        k = max(1, min(int(k), len(self.matrix)))
        q = self.encode_query(query)
        if self.index.__class__.__module__.startswith("faiss"):
            scores, indices = self.index.search(q, k)
            return scores[0], indices[0]
        distances, indices = self.index.kneighbors(q, n_neighbors=k)
        return 1.0 - distances[0], indices[0]

    def score_indices(self, query: str, indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Score a query against a restricted candidate set using the shared embedding matrix."""
        if self.matrix is None:
            raise RuntimeError("Store is not fitted.")
        indices = np.asarray(list(indices), dtype=np.int64)
        if len(indices) == 0:
            return np.array([], dtype=np.float32), indices
        q = self.encode_query(query)[0]
        candidate_vectors = self.matrix[indices]
        scores = np.matmul(candidate_vectors, q)
        order = np.argsort(-scores)
        return scores[order].astype("float32"), indices[order]

    def metadata(self) -> dict:
        return {
            "model_name": self.model_name,
            "backend_requested": self.backend,
            "backend_used": self.backend_used,
            "dimension": int(self.matrix.shape[1]) if self.matrix is not None else None,
            "document_count": int(len(self.matrix)) if self.matrix is not None else 0,
            "index_backend_used": self.index_backend_used,
        }

    def save(self, directory: str | Path) -> None:
        p = Path(directory)
        p.mkdir(parents=True, exist_ok=True)
        if self.matrix is None:
            raise RuntimeError("Nothing to save: fit the store first.")
        np.save(p / "embeddings.npy", self.matrix)
        with open(p / "meta.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata(), f, indent=2)
