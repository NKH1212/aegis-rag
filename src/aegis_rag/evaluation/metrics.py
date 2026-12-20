"""Retrieval and generation evaluation metrics for RAG quality gates."""

from __future__ import annotations

import math


def hit_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    """1.0 if at least one expected document appears in top-k retrieved results, else 0.0."""
    if not expected_doc_ids:
        return 1.0
    top_k_set = set(retrieved_doc_ids[:k])
    return 1.0 if any(doc_id in top_k_set for doc_id in expected_doc_ids) else 0.0


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    """Fraction of unique expected documents retrieved within top-k."""
    if not expected_doc_ids:
        return 1.0
    expected_set = set(expected_doc_ids)
    found = expected_set & set(retrieved_doc_ids[:k])
    return len(found) / len(expected_set)


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """Reciprocal rank (1 / first relevant rank) over deduplicated retrieved doc_ids."""
    if not expected_doc_ids:
        return 1.0
    expected_set = set(expected_doc_ids)
    deduped = list(dict.fromkeys(retrieved_doc_ids))
    for rank, doc_id in enumerate(deduped, start=1):
        if doc_id in expected_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int = 5) -> float:
    """Binary Normalized Discounted Cumulative Gain at k over deduplicated doc_ids."""
    if not expected_doc_ids:
        return 1.0
    expected_set = set(expected_doc_ids)
    deduped = list(dict.fromkeys(retrieved_doc_ids))[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(deduped, start=1):
        if doc_id in expected_set:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    """Fraction of expected ground-truth answer facts present in the generated response."""
    if not expected_keywords:
        return 1.0
    lowered = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lowered)
    return hits / len(expected_keywords)


def percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile (0..100) using nearest-rank interpolation."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)
