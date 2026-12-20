"""From-scratch Okapi BM25 sparse retriever with multi-tenant and metadata filtering."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from aegis_rag.models import Chunk
from aegis_rag.retrieval.tokenizer import tokenize


def matches_filters(
    chunk: Chunk,
    *,
    tenant_id: str,
    metadata_filter: dict[str, Any] | None = None,
) -> bool:
    """Enforce tenant isolation and optional metadata equality predicates."""
    if chunk.tenant_id != tenant_id:
        return False
    if not metadata_filter:
        return True
    return all(chunk.metadata.get(k) == v for k, v in metadata_filter.items())


class BM25Index:
    """In-memory Okapi BM25 inverted index.

    Implements standard BM25 scoring:
        score(q, d) = sum_{t in q} IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |d| / avgdl))
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, Chunk] = {}
        self._doc_term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._inverted: dict[str, set[str]] = defaultdict(set)
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Index a batch of chunks idempotently by chunk_id."""
        for chunk in chunks:
            if chunk.chunk_id in self._chunks:
                self._remove_chunk_internal(chunk.chunk_id)
            tokens = tokenize(f"{chunk.title} {chunk.heading_path} {chunk.content}")
            tf = Counter(tokens)
            self._chunks[chunk.chunk_id] = chunk
            self._doc_term_freqs[chunk.chunk_id] = tf
            self._doc_lengths[chunk.chunk_id] = len(tokens)
            for term in tf:
                self._inverted[term].add(chunk.chunk_id)
        self._recompute_avgdl()

    def _remove_chunk_internal(self, chunk_id: str) -> None:
        old_tf = self._doc_term_freqs.pop(chunk_id, None)
        self._doc_lengths.pop(chunk_id, None)
        self._chunks.pop(chunk_id, None)
        if old_tf:
            for term in old_tf:
                postings = self._inverted.get(term)
                if postings:
                    postings.discard(chunk_id)
                    if not postings:
                        self._inverted.pop(term, None)

    def _recompute_avgdl(self) -> None:
        if not self._doc_lengths:
            self._avgdl = 0.0
        else:
            self._avgdl = sum(self._doc_lengths.values()) / len(self._doc_lengths)

    def _idf(self, term: str) -> float:
        n_docs = len(self._chunks)
        df = len(self._inverted.get(term, ()))
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        tenant_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return top-k `(Chunk, bm25_score)` pairs sorted descending."""
        if not self._chunks:
            return []

        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        avgdl = self._avgdl or 1.0
        scores: dict[str, float] = defaultdict(float)

        for term in set(q_tokens):
            postings = self._inverted.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for chunk_id in postings:
                chunk = self._chunks[chunk_id]
                if not matches_filters(chunk, tenant_id=tenant_id, metadata_filter=metadata_filter):
                    continue
                tf = self._doc_term_freqs[chunk_id][term]
                dl = self._doc_lengths[chunk_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[chunk_id] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(self._chunks[cid], round(score, 6)) for cid, score in ranked]
