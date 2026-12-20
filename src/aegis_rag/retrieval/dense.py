"""Dense vector retrieval with pluggable embedding backends (local deterministic & OpenAI-compatible)."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Any, Protocol

import httpx
import numpy as np

from aegis_rag.models import Chunk
from aegis_rag.retrieval.bm25 import matches_filters
from aegis_rag.retrieval.tokenizer import char_ngrams, tokenize


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    dim: int

    def fit_corpus(self, texts: list[str]) -> None: ...

    def embed_texts(self, texts: list[str]) -> np.ndarray: ...


class LocalHashedTFIDFEmbedder:
    """Deterministic local dense embedder using signed feature hashing over tokens + char n-grams.

    Produces L2-normalized dense vectors with zero external dependencies or API keys,
    making offline development, deterministic unit tests, and CI eval gates fast and reproducible.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self._df: Counter[str] = Counter()
        self._num_docs: int = 0

    def _extract_features(self, text: str) -> Counter[str]:
        tokens = tokenize(text)
        grams = char_ngrams(text, (3, 4))
        counts: Counter[str] = Counter()
        # Weight whole tokens higher than subword n-grams.
        for tok in tokens:
            counts[f"t:{tok}"] += 2.0
        for g in grams:
            counts[g] += 0.45
        return counts

    def fit_corpus(self, texts: list[str]) -> None:
        for text in texts:
            feats = self._extract_features(text)
            for feat in feats:
                self._df[feat] += 1
            self._num_docs += 1

    def _hash_bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if (val >> 63) == 0 else -1.0
        return idx, sign

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        n_docs = max(self._num_docs, 1)

        for row_idx, text in enumerate(texts):
            feats = self._extract_features(text)
            vec = matrix[row_idx]
            for feat, tf in feats.items():
                df = self._df.get(feat, 0)
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                bucket, sign = self._hash_bucket(feat)
                vec[bucket] += sign * (1.0 + math.log1p(tf)) * idf

            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm

        return matrix


class OpenAIEmbeddingProvider:
    """OpenAI-compatible `/embeddings` HTTP client (supports OpenAI, SiliconFlow, vLLM, DashScope)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dim = dim
        self.timeout = timeout

    def fit_corpus(self, texts: list[str]) -> None:
        return None

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": texts}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()["data"]
        vectors = np.array([item["embedding"] for item in data], dtype=np.float32)
        self.dim = vectors.shape[1]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return vectors / norms


class DenseVectorIndex:
    """In-memory L2-normalized dense vector store with cosine similarity search."""

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self.embedder: EmbeddingProvider = embedder or LocalHashedTFIDFEmbedder()
        self._chunks: list[Chunk] = []
        self._chunk_id_to_idx: dict[str, int] = {}
        self._matrix: np.ndarray | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add or replace chunks and update the dense embedding matrix."""
        if not chunks:
            return

        for chunk in chunks:
            if chunk.chunk_id in self._chunk_id_to_idx:
                idx = self._chunk_id_to_idx[chunk.chunk_id]
                self._chunks[idx] = chunk
            else:
                self._chunk_id_to_idx[chunk.chunk_id] = len(self._chunks)
                self._chunks.append(chunk)

        texts = [f"{c.title} {c.heading_path}\n{c.content}" for c in self._chunks]
        self.embedder.fit_corpus(texts)
        self._matrix = self.embedder.embed_texts(texts)

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        tenant_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return top-k `(Chunk, cosine_similarity)` pairs filtered by tenant & metadata."""
        if not self._chunks or self._matrix is None:
            return []

        q_vec = self.embedder.embed_texts([query])[0]
        sims = self._matrix @ q_vec

        scored: list[tuple[Chunk, float]] = []
        for idx, score in enumerate(sims):
            chunk = self._chunks[idx]
            if not matches_filters(chunk, tenant_id=tenant_id, metadata_filter=metadata_filter):
                continue
            val = float(score)
            if val > 0.0:
                scored.append((chunk, round(val, 6)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
