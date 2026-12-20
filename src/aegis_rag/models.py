"""Strongly-typed domain models for ingestion, retrieval, routing, guardrails, and evaluation."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RouteType(StrEnum):
    """Adaptive query routing destinations."""

    DIRECT = "direct"
    RAG = "rag"
    MULTI_HOP_RAG = "multi_hop_rag"
    TOOL_CALL = "tool_call"


class RetrievalMode(StrEnum):
    """Supported retrieval ablation modes."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class Document(BaseModel):
    """Raw input document before chunking."""

    doc_id: str
    title: str
    content: str
    source: str = ""
    tenant_id: str = "default"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Indexed text chunk with structural provenance."""

    chunk_id: str
    doc_id: str
    title: str
    heading_path: str = ""
    content: str
    content_hash: str
    tenant_id: str = "default"
    chunk_index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class StageRanks(BaseModel):
    """Per-stage rank & score lineage for retrieval explainability."""

    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None


class RetrievedChunk(BaseModel):
    """A retrieved chunk paired with its score and stage lineage."""

    chunk: Chunk
    score: float
    stage_ranks: StageRanks = Field(default_factory=StageRanks)
    relevance_grade: float | None = None
    is_relevant: bool = True


class RouteDecision(BaseModel):
    """Output of the adaptive query router."""

    route: RouteType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    sub_queries: list[str] = Field(default_factory=list)
    tool_name: str | None = None
    tool_args: dict[str, Any] = Field(default_factory=dict)


class ToolCallResult(BaseModel):
    """Structured result of a tool invocation."""

    tool_name: str
    arguments: dict[str, Any]
    success: bool
    output: Any = None
    error: str | None = None
    requires_approval: bool = False
    approval_status: str = "not_required"


class CitationCheck(BaseModel):
    """Post-generation hallucination & citation verification report."""

    cited_ids: list[str] = Field(default_factory=list)
    valid_cited_ids: list[str] = Field(default_factory=list)
    invalid_cited_ids: list[str] = Field(default_factory=list)
    faithfulness_score: float = Field(default=1.0, ge=0.0, le=1.0)
    passed: bool = True
    unsupported_claims: list[str] = Field(default_factory=list)


class TraceSpan(BaseModel):
    """Single stage latency and metadata span."""

    name: str
    duration_ms: float
    attributes: dict[str, Any] = Field(default_factory=dict)


class ExecutionTrace(BaseModel):
    """Complete request execution trace for observability and debugging."""

    trace_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    tenant_id: str = "default"
    query: str
    rewritten_queries: list[str] = Field(default_factory=list)
    route: RouteType = RouteType.RAG
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    retry_count: int = 0
    abstained: bool = False
    faithfulness_score: float = 1.0
    total_duration_ms: float = 0.0
    spans: list[TraceSpan] = Field(default_factory=list)


class QueryRequest(BaseModel):
    """API request payload for querying AegisRAG."""

    query: str = Field(min_length=1, max_length=4000)
    tenant_id: str = "default"
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    top_k: int | None = Field(default=None, ge=1, le=50)
    approve_write_tools: bool = False
    metadata_filter: dict[str, Any] | None = None


class QueryResponse(BaseModel):
    """Structured response returned by AegisRAG."""

    trace_id: str
    query: str
    answer: str
    route: RouteType
    abstained: bool = False
    citations: list[dict[str, Any]] = Field(default_factory=list)
    citation_check: CitationCheck = Field(default_factory=CitationCheck)
    tool_result: ToolCallResult | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    trace: ExecutionTrace


class EvalSample(BaseModel):
    """Single labelled test case in the golden evaluation set."""

    sample_id: str
    query: str
    expected_route: RouteType
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    category: str = "single_hop"
    tenant_id: str = "default"


class EvalMetrics(BaseModel):
    """Aggregated retrieval and generation evaluation metrics."""

    mode: RetrievalMode
    total_samples: int
    answerable_samples: int
    unanswerable_samples: int
    hit_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    route_accuracy: float
    citation_validity: float
    avg_faithfulness: float
    abstention_accuracy: float
    keyword_coverage: float
    avg_latency_ms: float
    p95_latency_ms: float
