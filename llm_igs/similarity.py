"""Text-Based Similarity Search TBS(C, phi, k) with cached embeddings (Section 4)."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple


class EmbeddingBackend(Protocol):
    """Pluggable text embedding backend for TBS similarity pruning."""

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        """Encode ``texts`` into L2-normalized dense vectors."""
        ...


class SentenceTransformerBackend:
    """Lazy-loaded SentenceTransformer encoder (loaded once and reused)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None) -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            kwargs = {"device": self.device} if self.device is not None else {}
            self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def encode(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        embeddings = model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist() if hasattr(embeddings, "tolist") else [list(v) for v in embeddings]


def _normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [x / norm for x in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class SimilarityIndex:
    """Cached semantic similarity index for Text-Based Similarity Search TBS(C, phi, k).

    Avoids reloading the encoder and re-encoding hierarchy concepts on every query.
    Uses NumPy vectorized matrix multiplication when NumPy is installed, falling back
    to pure Python dot products otherwise.
    """

    def __init__(
        self,
        backend: Optional[EmbeddingBackend] = None,
        model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        self.backend: EmbeddingBackend = backend or SentenceTransformerBackend(model_name=model_name)
        self._cache: Dict[str, List[float]] = {}
        try:
            import numpy as np  # type: ignore

            self._np = np
        except ImportError:
            self._np = None

    def precompute(self, texts: Iterable[str]) -> None:
        """Encode and cache embeddings for all unseen ``texts`` in one batch."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if not missing:
            return
        vectors = self.backend.encode(missing)
        for text, vec in zip(missing, vectors):
            self._cache[text] = _normalize(vec)

    def score_texts(
        self,
        candidate_texts: Sequence[str],
        query_text: str,
    ) -> List[Tuple[str, float]]:
        """Score unique ``candidate_texts`` against ``query_text`` in descending order."""
        unique_candidates = list(dict.fromkeys(candidate_texts))
        if not unique_candidates:
            return []

        self.precompute(unique_candidates)
        query_vecs = self.backend.encode([query_text])
        query_vec = _normalize(query_vecs[0])

        if self._np is not None:
            np = self._np
            mat = np.asarray([self._cache[t] for t in unique_candidates], dtype=np.float32)
            q = np.asarray(query_vec, dtype=np.float32)
            scores = (mat @ q).tolist()
        else:
            scores = [_dot(self._cache[t], query_vec) for t in unique_candidates]

        ranked = list(zip(unique_candidates, scores))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked

    def top_k(
        self,
        candidate_texts: Sequence[str],
        query_text: str,
        k: int,
    ) -> List[Tuple[str, float]]:
        """Return the top-k (text, similarity_score) pairs for TBS(C, phi, k)."""
        if k <= 0:
            return []
        ranked = self.score_texts(candidate_texts, query_text)
        return ranked[:k]
