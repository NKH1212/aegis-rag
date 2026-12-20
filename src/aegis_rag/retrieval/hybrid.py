"""Unified Hybrid Retriever orchestrating BM25, Dense, RRF Fusion, and Reranking."""

from __future__ import annotations

from typing import Any

from aegis_rag.models import Chunk, RetrievalMode, RetrievedChunk, StageRanks
from aegis_rag.retrieval.bm25 import BM25Index
from aegis_rag.retrieval.dense import DenseVectorIndex, EmbeddingProvider
from aegis_rag.retrieval.fusion import rrf_fuse
from aegis_rag.retrieval.reranker import BaseReranker, LexicalSemanticCrossScorer


class HybridRetriever:
    """Production-style retriever supporting all four ablation modes over a shared index.

    Modes:
    - `BM25`: Sparse Okapi BM25 lexical search only.
    - `DENSE`: Dense cosine similarity search only.
    - `HYBRID`: Weighted RRF merging BM25 + Dense rankings.
    - `HYBRID_RERANK`: Weighted RRF (top-K) followed by second-stage cross-reranking (top-N).
    """

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: BaseReranker | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 0.45,
        dense_weight: float = 0.55,
    ) -> None:
        self.bm25 = BM25Index()
        self.dense = DenseVectorIndex(embedder=embedder)
        self.reranker: BaseReranker = reranker or LexicalSemanticCrossScorer()
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self._chunks: dict[str, Chunk] = {}

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Index chunks into both sparse BM25 and dense vector stores."""
        if not chunks:
            return 0
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        self.bm25.add_chunks(chunks)
        self.dense.add_chunks(chunks)
        return len(chunks)

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        top_k: int = 12,
        rerank_top_n: int = 5,
        tenant_id: str = "default",
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run retrieval under the specified ablation mode with strict tenant isolation."""
        if self.chunk_count == 0:
            return []

        if mode == RetrievalMode.BM25:
            raw = self.bm25.search(
                query,
                top_k=rerank_top_n,
                tenant_id=tenant_id,
                metadata_filter=metadata_filter,
            )
            return [
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    stage_ranks=StageRanks(bm25_rank=idx, bm25_score=score),
                )
                for idx, (chunk, score) in enumerate(raw, start=1)
            ]

        if mode == RetrievalMode.DENSE:
            raw = self.dense.search(
                query,
                top_k=rerank_top_n,
                tenant_id=tenant_id,
                metadata_filter=metadata_filter,
            )
            return [
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    stage_ranks=StageRanks(dense_rank=idx, dense_score=score),
                )
                for idx, (chunk, score) in enumerate(raw, start=1)
            ]

        bm25_hits = self.bm25.search(
            query,
            top_k=top_k,
            tenant_id=tenant_id,
            metadata_filter=metadata_filter,
        )
        dense_hits = self.dense.search(
            query,
            top_k=top_k,
            tenant_id=tenant_id,
            metadata_filter=metadata_filter,
        )
        fused = rrf_fuse(
            bm25_hits,
            dense_hits,
            k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
            top_k=top_k,
        )

        if mode == RetrievalMode.HYBRID:
            return fused[:rerank_top_n]

        return self.reranker.rerank(query, fused, top_n=rerank_top_n)
