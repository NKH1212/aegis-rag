"""Second-stage rerankers for high-precision top-N context selection."""

from __future__ import annotations

import math
from typing import Protocol

import httpx

from aegis_rag.models import RetrievedChunk
from aegis_rag.retrieval.tokenizer import tokenize


class BaseReranker(Protocol):
    """Protocol for second-stage cross-encoder or LLM rerankers."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int = 5,
    ) -> list[RetrievedChunk]: ...


class LexicalSemanticCrossScorer:
    """Deterministic cross-scoring reranker combining term coverage, heading alignment, and proximity.

    Designed for zero-latency offline execution & reproducible CI benchmarks while preserving
    the exact interface of neural Cross-Encoder rerankers (e.g., BGE-Reranker / Cohere Rerank).
    """

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_lower = query.lower().strip()
        max_prior = max((c.score for c in candidates), default=1.0) or 1.0

        # Compute candidate-local IDF so rare query terms carry more weight during reranking.
        n_cand = len(candidates)
        cand_df: dict[str, int] = {}
        cand_token_lists: list[list[str]] = []
        for item in candidates:
            toks = tokenize(item.chunk.content)
            cand_token_lists.append(toks)
            tok_set = set(toks)
            for qt in q_set:
                if qt in tok_set:
                    cand_df[qt] = cand_df.get(qt, 0) + 1

        rescored: list[tuple[RetrievedChunk, float]] = []
        for item, doc_tokens in zip(candidates, cand_token_lists, strict=True):
            doc_set = set(doc_tokens)
            heading_set = set(tokenize(f"{item.chunk.title} {item.chunk.heading_path}"))

            # 1. IDF-weighted query term coverage
            total_w = 0.0
            matched_w = 0.0
            for qt in q_set:
                w = math.log((n_cand + 1.0) / (cand_df.get(qt, 0) + 1.0)) + 1.0
                total_w += w
                if qt in doc_set:
                    matched_w += w
            coverage = (matched_w / total_w) if total_w > 0 else 0.0

            # 2. Title & heading alignment boost
            heading_overlap = (
                len(q_set & heading_set) / len(q_set) if q_set else 0.0
            )

            # 3. Exact phrase / compact span proximity bonus
            phrase_bonus = 0.15 if (len(q_lower) >= 6 and q_lower in item.chunk.content.lower()) else 0.0
            proximity = self._span_proximity(q_set, doc_tokens)

            # 4. Normalized upstream RRF prior
            prior = item.score / max_prior

            cross_score = (
                0.48 * coverage
                + 0.20 * heading_overlap
                + 0.17 * proximity
                + 0.15 * prior
                + phrase_bonus
            )
            cross_score = min(1.0, round(cross_score, 6))
            rescored.append((item, cross_score))

        rescored.sort(key=lambda pair: pair[1], reverse=True)
        output: list[RetrievedChunk] = []
        for rank, (item, r_score) in enumerate(rescored[:top_n], start=1):
            updated_ranks = item.stage_ranks.model_copy(
                update={"rerank_rank": rank, "rerank_score": r_score}
            )
            output.append(
                item.model_copy(update={"score": r_score, "stage_ranks": updated_ranks})
            )
        return output

    @staticmethod
    def _span_proximity(q_set: set[str], doc_tokens: list[str]) -> float:
        """Reward chunks where matched query terms appear close together."""
        positions = [idx for idx, tok in enumerate(doc_tokens) if tok in q_set]
        if len(positions) <= 1:
            return 0.5 if len(positions) == 1 else 0.0
        span = positions[-1] - positions[0] + 1
        density = len(positions) / max(span, 1)
        return min(1.0, density)


class CrossEncoderAPIReranker:
    """HTTP Cross-Encoder reranker (compatible with Jina / Cohere / SiliconFlow / vLLM `/rerank`).

    Automatically falls back to `LexicalSemanticCrossScorer` on network/API errors so
    availability degrades gracefully in production.
    """

    def __init__(
        self,
        api_key: str,
        endpoint: str,
        model: str = "BAAI/bge-reranker-v2-m3",
        timeout: float = 15.0,
    ) -> None:
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        self._fallback = LexicalSemanticCrossScorer()

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "query": query,
                "documents": [c.chunk.content for c in candidates],
                "top_n": min(top_n, len(candidates)),
            }
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(self.endpoint, headers=headers, json=payload)
                resp.raise_for_status()
                results = resp.json().get("results", [])

            reranked: list[RetrievedChunk] = []
            for rank, item in enumerate(results[:top_n], start=1):
                orig = candidates[int(item["index"])]
                score = round(float(item["relevance_score"]), 6)
                ranks = orig.stage_ranks.model_copy(
                    update={"rerank_rank": rank, "rerank_score": score}
                )
                reranked.append(orig.model_copy(update={"score": score, "stage_ranks": ranks}))
            return reranked
        except Exception:
            return self._fallback.rerank(query, candidates, top_n=top_n)
