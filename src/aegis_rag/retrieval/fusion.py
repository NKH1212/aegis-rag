"""Weighted Reciprocal Rank Fusion (RRF) with per-stage rank lineage."""

from __future__ import annotations

from aegis_rag.models import Chunk, RetrievedChunk, StageRanks


def rrf_fuse(
    bm25_results: list[tuple[Chunk, float]],
    dense_results: list[tuple[Chunk, float]],
    *,
    k: int = 60,
    bm25_weight: float = 0.45,
    dense_weight: float = 0.55,
    top_k: int = 12,
) -> list[RetrievedChunk]:
    """Merge sparse BM25 and dense retrieval lists via weighted Reciprocal Rank Fusion.

    Formula:
        rrf_score(d) = w_bm25 / (k + rank_bm25(d)) + w_dense / (k + rank_dense(d))

    Every returned `RetrievedChunk` retains its exact upstream BM25/Dense rank and score
    so retrieval pipelines remain transparent and auditable.
    """
    chunks_by_id: dict[str, Chunk] = {}
    ranks_by_id: dict[str, StageRanks] = {}
    rrf_scores: dict[str, float] = {}

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        cid = chunk.chunk_id
        chunks_by_id[cid] = chunk
        ranks_by_id.setdefault(cid, StageRanks())
        ranks_by_id[cid].bm25_rank = rank
        ranks_by_id[cid].bm25_score = score
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + bm25_weight / (k + rank)

    for rank, (chunk, score) in enumerate(dense_results, start=1):
        cid = chunk.chunk_id
        chunks_by_id[cid] = chunk
        ranks_by_id.setdefault(cid, StageRanks())
        ranks_by_id[cid].dense_rank = rank
        ranks_by_id[cid].dense_score = score
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + dense_weight / (k + rank)

    ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    fused: list[RetrievedChunk] = []
    for rrf_rank, (cid, rrf_score) in enumerate(ordered, start=1):
        stage = ranks_by_id[cid]
        stage.rrf_rank = rrf_rank
        stage.rrf_score = round(rrf_score, 6)
        fused.append(
            RetrievedChunk(
                chunk=chunks_by_id[cid],
                score=round(rrf_score, 6),
                stage_ranks=stage,
            )
        )
    return fused
