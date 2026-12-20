"""Unit tests for bilingual tokenizer, BM25, Dense, RRF Fusion, Reranker, and tenant isolation."""

from pathlib import Path

from aegis_rag.ingestion.chunker import HeadingAwareChunker, load_markdown_directory
from aegis_rag.models import Document, RetrievalMode
from aegis_rag.retrieval.hybrid import HybridRetriever
from aegis_rag.retrieval.tokenizer import tokenize


def _build_retriever() -> HybridRetriever:
    chunker = HeadingAwareChunker(chunk_size=450, chunk_overlap=80)
    retriever = HybridRetriever()
    docs = load_markdown_directory(Path("data/enterprise_kb"), tenant_id="default")
    chunks = [c for d in docs for c in chunker.chunk_document(d)]
    retriever.add_chunks(chunks)
    return retriever


def test_bilingual_tokenizer_handles_en_and_cjk() -> None:
    tokens = tokenize("AES-256-GCM 密钥轮换与 HTTP 429 限流")
    assert "aes-256-gcm" in tokens
    assert "429" in tokens
    assert "密钥" in tokens
    assert "限流" in tokens


def test_hybrid_rerank_preserves_stage_rank_lineage() -> None:
    retriever = _build_retriever()
    results = retriever.retrieve(
        "What is the KMS Customer Master Key rotation period and AES-256-GCM encryption?",
        mode=RetrievalMode.HYBRID_RERANK,
    )
    assert len(results) > 0
    top = results[0]
    assert top.chunk.doc_id == "security_compliance"
    assert top.stage_ranks.rrf_rank is not None
    assert top.stage_ranks.rerank_rank == 1
    assert top.stage_ranks.bm25_rank is not None or top.stage_ranks.dense_rank is not None


def test_multi_tenant_isolation_prevents_cross_tenant_leakage() -> None:
    chunker = HeadingAwareChunker()
    retriever = HybridRetriever()
    doc_a = Document(
        doc_id="secret_a",
        title="Tenant A Secret",
        content="Project Falcon launch code is ALPHA-9981.",
        tenant_id="tenant_a",
    )
    doc_b = Document(
        doc_id="secret_b",
        title="Tenant B Secret",
        content="Project Osprey launch code is BETA-4420.",
        tenant_id="tenant_b",
    )
    retriever.add_chunks(chunker.chunk_document(doc_a) + chunker.chunk_document(doc_b))

    res_a = retriever.retrieve("ALPHA-9981 launch code", tenant_id="tenant_a")
    res_b_trying_a = retriever.retrieve("ALPHA-9981 launch code", tenant_id="tenant_b")

    assert len(res_a) == 1
    assert res_a[0].chunk.tenant_id == "tenant_a"
    assert all(r.chunk.tenant_id == "tenant_b" for r in res_b_trying_a)
    assert all("ALPHA-9981" not in r.chunk.content for r in res_b_trying_a)
