"""Evaluation and ablation benchmark runner across BM25, Dense, Hybrid, and Hybrid+Rerank."""

from __future__ import annotations

import json
from pathlib import Path

from aegis_rag.agent.orchestrator import AgenticRAGOrchestrator
from aegis_rag.evaluation.metrics import (
    hit_at_k,
    keyword_coverage,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from aegis_rag.models import EvalMetrics, EvalSample, QueryRequest, RetrievalMode


def load_eval_dataset(path: Path) -> list[EvalSample]:
    """Load golden evaluation samples from a JSONL file."""
    samples: list[EvalSample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        samples.append(EvalSample.model_validate(json.loads(stripped)))
    return samples


async def evaluate_mode(
    orchestrator: AgenticRAGOrchestrator,
    samples: list[EvalSample],
    *,
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
    k: int = 5,
) -> EvalMetrics:
    """Evaluate the full Agentic RAG pipeline under a specific retrieval ablation mode."""
    hit_scores: list[float] = []
    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    ndcg_scores: list[float] = []
    route_hits: list[float] = []
    citation_valid_scores: list[float] = []
    faithfulness_scores: list[float] = []
    abstention_hits: list[float] = []
    kw_scores: list[float] = []
    latencies: list[float] = []

    answerable_count = 0
    unanswerable_count = 0

    for sample in samples:
        req = QueryRequest(
            query=sample.query,
            tenant_id=sample.tenant_id,
            retrieval_mode=mode,
        )
        resp = await orchestrator.run(req)
        latencies.append(resp.trace.total_duration_ms)
        route_hits.append(1.0 if resp.route == sample.expected_route else 0.0)

        if sample.should_abstain:
            unanswerable_count += 1
            abstention_hits.append(1.0 if resp.abstained else 0.0)
            continue

        answerable_count += 1
        abstention_hits.append(1.0 if not resp.abstained else 0.0)

        if sample.expected_doc_ids:
            retrieved_docs = [item.chunk.doc_id for item in resp.retrieved_chunks]
            hit_scores.append(hit_at_k(retrieved_docs, sample.expected_doc_ids, k=k))
            recall_scores.append(recall_at_k(retrieved_docs, sample.expected_doc_ids, k=k))
            mrr_scores.append(reciprocal_rank(retrieved_docs, sample.expected_doc_ids))
            ndcg_scores.append(ndcg_at_k(retrieved_docs, sample.expected_doc_ids, k=k))

            valid_cites = len(resp.citation_check.invalid_cited_ids) == 0 and len(
                resp.citation_check.valid_cited_ids
            ) > 0
            citation_valid_scores.append(1.0 if valid_cites else 0.0)
            faithfulness_scores.append(resp.citation_check.faithfulness_score)

        if sample.expected_keywords:
            kw_scores.append(keyword_coverage(resp.answer, sample.expected_keywords))

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return EvalMetrics(
        mode=mode,
        total_samples=len(samples),
        answerable_samples=answerable_count,
        unanswerable_samples=unanswerable_count,
        hit_at_k=_mean(hit_scores),
        recall_at_k=_mean(recall_scores),
        mrr=_mean(mrr_scores),
        ndcg_at_k=_mean(ndcg_scores),
        route_accuracy=_mean(route_hits),
        citation_validity=_mean(citation_valid_scores),
        avg_faithfulness=_mean(faithfulness_scores),
        abstention_accuracy=_mean(abstention_hits),
        keyword_coverage=_mean(kw_scores),
        avg_latency_ms=round(sum(latencies) / max(len(latencies), 1), 3),
        p95_latency_ms=percentile(latencies, 95.0),
    )


async def run_ablation_suite(
    orchestrator: AgenticRAGOrchestrator,
    samples: list[EvalSample],
    modes: list[RetrievalMode] | None = None,
) -> list[EvalMetrics]:
    """Run apples-to-apples ablation across all retrieval configurations."""
    target_modes = modes or [
        RetrievalMode.BM25,
        RetrievalMode.DENSE,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID_RERANK,
    ]
    results: list[EvalMetrics] = []
    for mode in target_modes:
        results.append(await evaluate_mode(orchestrator, samples, mode=mode))
    return results


def format_ablation_markdown(reports: list[EvalMetrics]) -> str:
    """Render ablation benchmark metrics as a GitHub-flavored Markdown table."""
    lines = [
        "| Mode | Hit@5 | Recall@5 | MRR | nDCG@5 | Route Acc | Citation Valid | Faithfulness | Abstain Acc | Keyword Cov | P95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.mode.value}` | {r.hit_at_k:.3f} | {r.recall_at_k:.3f} | {r.mrr:.3f} | "
            f"{r.ndcg_at_k:.3f} | {r.route_accuracy:.3f} | {r.citation_validity:.3f} | "
            f"{r.avg_faithfulness:.3f} | {r.abstention_accuracy:.3f} | "
            f"{r.keyword_coverage:.3f} | {r.p95_latency_ms:.2f} |"
        )
    return "\n".join(lines)
