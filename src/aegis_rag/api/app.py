"""FastAPI application exposing ingestion, Agentic RAG query, SSE streaming, traces, and evals."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from aegis_rag import __version__
from aegis_rag.agent.orchestrator import AgenticRAGOrchestrator
from aegis_rag.config import Settings, get_settings
from aegis_rag.evaluation.runner import load_eval_dataset, run_ablation_suite
from aegis_rag.ingestion.chunker import HeadingAwareChunker, load_markdown_directory
from aegis_rag.models import Document, QueryRequest, QueryResponse, RetrievalMode
from aegis_rag.observability.tracer import TraceStore
from aegis_rag.retrieval.dense import LocalHashedTFIDFEmbedder, OpenAIEmbeddingProvider
from aegis_rag.retrieval.hybrid import HybridRetriever


class IngestRequest(BaseModel):
    """Payload to ingest one or more documents into a tenant namespace."""

    documents: list[Document] = Field(min_length=1)


class IngestResponse(BaseModel):
    """Summary of ingested documents and indexed chunks."""

    ingested_documents: int
    indexed_chunks: int
    total_chunks: int


class EvalRunRequest(BaseModel):
    """Request to run the golden ablation benchmark."""

    dataset_path: str = "evals/golden_dataset.jsonl"
    modes: list[RetrievalMode] | None = None


class AegisContainer:
    """Holds wired application services for dependency injection & clean testing."""

    def __init__(self, settings: Settings | None = None, *, autoload_kb: bool = True) -> None:
        self.settings = settings or get_settings()
        self.chunker = HeadingAwareChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embedder = (
            OpenAIEmbeddingProvider(
                api_key=self.settings.llm_api_key,
                base_url=self.settings.llm_base_url,
                model=self.settings.embedding_model,
                dim=self.settings.embedding_dim,
            )
            if self.settings.embedding_provider == "openai" and self.settings.llm_api_key
            else LocalHashedTFIDFEmbedder(dim=self.settings.embedding_dim)
        )
        self.retriever = HybridRetriever(
            embedder=embedder,
            rrf_k=self.settings.rrf_k,
            bm25_weight=self.settings.bm25_weight,
            dense_weight=self.settings.dense_weight,
        )
        self.trace_store = TraceStore(jsonl_path=self.settings.trace_path)
        self.orchestrator = AgenticRAGOrchestrator(
            retriever=self.retriever,
            settings=self.settings,
            tracer_store=self.trace_store,
        )
        if autoload_kb and self.settings.default_kb_dir.exists():
            self.ingest_directory(self.settings.default_kb_dir)

    def ingest_documents(self, docs: list[Document]) -> int:
        all_chunks = []
        for doc in docs:
            all_chunks.extend(self.chunker.chunk_document(doc))
        return self.retriever.add_chunks(all_chunks)

    def ingest_directory(self, directory: Path, tenant_id: str = "default") -> int:
        docs = load_markdown_directory(directory, tenant_id=tenant_id)
        return self.ingest_documents(docs)


def create_app(
    *,
    settings: Settings | None = None,
    autoload_kb: bool = True,
) -> FastAPI:
    """Create and configure a FastAPI instance for AegisRAG."""
    container = AegisContainer(settings=settings, autoload_kb=autoload_kb)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = container
        yield

    app = FastAPI(
        title="AegisRAG — Enterprise Agentic RAG API",
        version=__version__,
        description=(
            "Enterprise Agentic RAG engine with Hybrid Retrieval (BM25 + Dense RRF), "
            "Reranking, Adaptive Query Routing, HITL Tool Calling, and Hallucination Guardrails."
        ),
        lifespan=lifespan,
    )
    app.state.container = container

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "indexed_chunks": container.retriever.chunk_count,
            "llm_provider": container.settings.llm_provider,
            "tools": [t["name"] for t in container.orchestrator.tools.list_tools()],
        }

    @app.get("/api/v1/tools")
    async def list_tools() -> dict[str, Any]:
        return {"tools": container.orchestrator.tools.list_tools()}

    @app.post("/api/v1/ingest", response_model=IngestResponse)
    async def ingest(payload: IngestRequest) -> IngestResponse:
        added = container.ingest_documents(payload.documents)
        return IngestResponse(
            ingested_documents=len(payload.documents),
            indexed_chunks=added,
            total_chunks=container.retriever.chunk_count,
        )

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def query(payload: QueryRequest) -> QueryResponse:
        return await container.orchestrator.run(payload)

    @app.post("/api/v1/query/stream")
    async def query_stream(payload: QueryRequest) -> EventSourceResponse:
        async def event_generator():
            async for item in container.orchestrator.stream(payload):
                yield {
                    "event": item["event"],
                    "data": json.dumps(item["data"], ensure_ascii=False),
                }

        return EventSourceResponse(event_generator())

    @app.get("/api/v1/traces")
    async def recent_traces(limit: int = 20) -> dict[str, Any]:
        traces = container.trace_store.recent(limit=max(1, min(limit, 100)))
        return {"traces": [t.model_dump() for t in traces]}

    @app.get("/api/v1/traces/{trace_id}")
    async def get_trace(trace_id: str) -> dict[str, Any]:
        trace = container.trace_store.get(trace_id)
        if not trace:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found")
        return trace.model_dump()

    @app.post("/api/v1/eval/run")
    async def run_eval(payload: EvalRunRequest) -> dict[str, Any]:
        path = Path(payload.dataset_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Eval dataset not found: {path}")
        samples = load_eval_dataset(path)
        reports = await run_ablation_suite(
            container.orchestrator,
            samples,
            modes=payload.modes,
        )
        return {"reports": [r.model_dump() for r in reports]}

    return app


app = create_app()
