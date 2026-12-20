# AegisRAG

**Enterprise Agentic RAG Engine** with **Hybrid Retrieval (Okapi BM25 + Dense RRF)**, **Two-Stage Reranking**, **Adaptive Query Routing**, **HITL-Gated Tool Calling**, **Hallucination & Citation Guardrails**, **SSE Streaming Observability**, and a **CI-Gated Evaluation Harness**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why AegisRAG?

Most RAG tutorials stop at *"embed chunks -> top-k -> prompt LLM"*. Production enterprise systems fail in subtler ways:
- **Exact-term miss**: pure semantic vectors miss identifiers like `HTTP 429`, `AES-256-GCM`, or `INC-2026-1042`.
- **Silent hallucinations**: weak retrieval context causes the LLM to fabricate facts or cite non-existent chunks.
- **Cross-tenant data leaks**: filtering `tenant_id` *after* retrieval leaks sensitive chunks into LLM prompts.
- **Unsafe agent writes**: tool-calling agents execute destructive mutations without human confirmation.
- **Blind tuning**: changing chunk sizes or RRF weights without regression metrics breaks quality silently.

**AegisRAG** addresses all five with clean, inspectable, zero-magic Python engineering that runs **100% deterministically offline** (zero API keys required for dev & CI) and switches seamlessly to any **OpenAI-compatible LLM / Embedding / Reranker API** (OpenAI, DeepSeek, Qwen, SiliconFlow, vLLM).

---

## Architecture

```mermaid
flowchart LR
    U["Query + tenant_id"] --> R["Adaptive Router"]
    R -->|Direct| D["Fast-Path LLM"]
    R -->|Tool Call| T["Pydantic Tool Registry"]
    T -->|Write Tool| HITL["HITL Approval Gate"]
    R -->|Single / Multi-Hop| H["Hybrid Retriever (BM25 + Dense -> RRF -> Rerank)"]
    H --> G["CRAG Relevance Grader"]
    G -->|Low Signal & Retries Left| RW["Query Rewriter"] --> H
    G -->|No Evidence| ABS["Calibrated Abstention"]
    G -->|Grounded Context| GEN["Grounded Generator ([chunk_id])"]
    GEN --> HC["Hallucination & Citation Verifier"]
    HC --> OUT["Response + Full ExecutionTrace (SSE / JSON)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for mathematical formulations and design trade-offs.

---

## Core Capabilities

| Layer | Implementation Highlights |
| --- | --- |
| **Ingestion** | Heading-aware Markdown chunker preserving ancestor breadcrumbs (`Title > Section > Subsection`) + SHA-256 deduplication |
| **Hybrid Retrieval** | Bilingual (EN + CJK) tokenizer, from-scratch Okapi BM25 (`k1=1.5, b=0.75`), pluggable Dense Vector Index, weighted Reciprocal Rank Fusion (`k=60`), and strict **retrieval-layer multi-tenant isolation** |
| **Reranking** | Two-stage Top-12 -> Top-5 reranker (`LexicalSemanticCrossScorer` + OpenAI/Jina/SiliconFlow `/rerank` adapter with graceful fallback) tracking full `BM25 -> Dense -> RRF -> Rerank` rank lineage |
| **Adaptive Routing** | 4-way intent router: `direct`, `rag`, `multi_hop_rag` (parallel sub-query decomposition via `asyncio.gather`), and `tool_call` |
| **Safe Tool Calling** | Pydantic v2 argument validation + **Human-in-the-Loop (HITL)** approval gate for high-risk write tools (`trigger_failover_drill`) |
| **Hallucination Guardrails** | Pre-generation CRAG relevance grading + bounded rewrite loop (`max_retries=2`) + calibrated abstention + post-generation `[chunk_id]` integrity & sentence-level faithfulness verification |
| **API & Observability** | Async FastAPI server with SSE streaming (`/api/v1/query/stream`), correlated per-stage millisecond span tracing, and JSONL trace persistence |
| **Evaluation & CI** | 20-sample versioned golden dataset (`single_hop`, `multi_hop`, `tool_call`, `direct`, `unanswerable`) with 4-way ablation benchmarking gated in `pytest` & GitHub Actions |

---

## Measured Ablation Benchmark

Run `aegis-rag eval --markdown` to reproduce directly against `evals/golden_dataset.jsonl` (offline deterministic mode, Python 3.14):

| Mode | Hit@5 | Recall@5 | MRR | nDCG@5 | Route Acc | Citation Valid | Faithfulness | Abstain Acc | Keyword Cov | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.822 | 1.000 | 0.971 | 3.09 |
| `dense` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.852 | 1.000 | 0.971 | 3.93 |
| `hybrid` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.814 | 1.000 | 0.971 | 4.48 |
| `hybrid_rerank` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.829 | 1.000 | 0.971 | 8.98 |

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/NKH1212/aegis-rag.git
cd aegis-rag
uv venv && uv pip install -e ".[dev]"
```

### 2. Query from CLI (Inspect Per-Stage Rank Lineage)

```bash
# Single-hop enterprise RAG query with BM25 / Dense / RRF / Rerank lineage
aegis-rag query "What are the Tier-0 failover RPO and RTO targets?" --show-chunks

# Multi-hop comparative query (decomposed into parallel sub-queries)
aegis-rag query "Compare Free Tier and Enterprise Tier API Gateway rate limits" --show-chunks

# Live structured tool call
aegis-rag query "Calculate the allowed downtime budget for 99.95% SLA over 30 days"

# High-risk write tool (blocked until --approve-write is passed)
aegis-rag query "Trigger failover drill in us-east-1"
aegis-rag query "Trigger failover drill in us-east-1" --approve-write

# Unanswerable query (triggers CRAG retries -> calibrated abstention)
aegis-rag query "What is the recipe for Sichuan mapo tofu?"
```

### 3. Run FastAPI Server & SSE Streaming

```bash
aegis-rag serve --host 127.0.0.1 --port 8000
```

```bash
curl -X POST http://127.0.0.1:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How often are KMS Customer Master Keys rotated?", "tenant_id": "default"}'
```

### 4. Switch to Live LLM / Embeddings (Optional)

Copy `.env.example` to `.env` and set your OpenAI-compatible credentials (works with OpenAI, DeepSeek, Qwen/DashScope, SiliconFlow, or local vLLM):

```env
AEGIS_LLM_PROVIDER=openai
AEGIS_LLM_API_KEY=sk-...
AEGIS_LLM_BASE_URL=https://api.openai.com/v1
AEGIS_LLM_MODEL=gpt-4o-mini
```

### 5. Run Tests & Evaluation Quality Gate

```bash
ruff check src tests
pytest -v
aegis-rag eval
```

---

## Project Layout

```text
aegis-rag/
├── .github/workflows/ci.yml      # Lint + pytest + RAG quality gate CI
├── data/enterprise_kb/           # 6 structured enterprise Markdown docs
├── docs/
│   ├── ARCHITECTURE.md           # Deep architecture & formulas
│   └── INTERVIEW_GUIDE.md        # Resume bullets & technical deep-dive Q&A
├── evals/golden_dataset.jsonl    # 20 labelled single-hop, multi-hop, tool & abstention cases
├── src/aegis_rag/
│   ├── ingestion/                # Heading-aware chunker & SHA-256 dedup
│   ├── retrieval/                # Bilingual tokenizer, Okapi BM25, Dense, RRF, Reranker
│   ├── agent/                    # Adaptive router, HITL tools, CRAG & hallucination guardrails
│   ├── llm/                      # Offline grounded & OpenAI-compatible async providers
│   ├── observability/            # Span trace builder & JSONL trace store
│   ├── evaluation/               # Hit@K, Recall@K, MRR, nDCG@K, Faithfulness, Ablation runner
│   ├── api/                      # FastAPI service + SSE streaming
│   └── cli.py                    # Click + Rich CLI
├── tests/                        # Unit, integration & CI quality-gate tests
├── Dockerfile
├── ROADMAP.md                    # Planned incremental milestones (v0.2 - v0.5)
└── pyproject.toml
```

---

## Roadmap & Docs

- Architecture & Trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Continuous Iteration Roadmap: [ROADMAP.md](ROADMAP.md)
- Resume & Technical Interview Prep: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)
