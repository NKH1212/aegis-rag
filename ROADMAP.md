# AegisRAG Continuous Iteration Roadmap

This roadmap tracks planned production enhancements designed for incremental, test-gated milestones (each shipped as clean commits with unit + eval verification).

## v0.1.0 — Core Enterprise Agentic RAG MVP (Completed)
- [x] Heading-aware Markdown chunker with SHA-256 deduplication
- [x] Bilingual (EN + CJK) tokenizer, from-scratch Okapi BM25, dense vector index, weighted RRF fusion, and stage-rank lineage
- [x] Second-stage pluggable reranker (`LexicalSemanticCrossScorer` + OpenAI/Jina/SiliconFlow `/rerank` HTTP adapter)
- [x] Adaptive 4-way query router (`direct`, `rag`, `multi_hop_rag`, `tool_call`)
- [x] Typed Pydantic tool registry with HITL approval gate for high-risk write operations
- [x] CRAG retrieval grader, bounded query rewriter, calibrated abstention, and post-generation hallucination/citation guardrail
- [x] FastAPI server with SSE streaming, TraceStore, Click/Rich CLI, 20-sample golden eval set, and GitHub Actions CI gate

## v0.2.0 — Persistence, PDF/DOCX Ingestion & Semantic Caching
- [ ] Add SQLite + FTS5 / persistent JSON snapshot backend so indexed chunks survive service restarts
- [ ] Add PDF (`pypdf`) and DOCX (`python-docx`) document loaders with page-number citation provenance
- [ ] Add query-level semantic & exact LRU response cache with tenant-scoped cache keys and cache-hit metrics in `ExecutionTrace`

## v0.3.0 — Advanced Retrieval & Contextual Compression
- [ ] Add Parent-Document / Small-to-Big chunk retrieval (retrieve fine child chunks, synthesize over parent section window)
- [ ] Add HyDE (Hypothetical Document Embeddings) query transformation toggle for ablation benchmarking
- [ ] Add contextual sentence compression before generation to cut prompt token cost by 30%+

## v0.4.0 — MCP Server Integration & Multi-Turn Memory
- [ ] Expose AegisRAG knowledge search & incident tools as a Model Context Protocol (`mcp`) server
- [ ] Add session-scoped conversation memory with coreference resolution for multi-turn follow-up queries
- [ ] Add Prometheus `/metrics` endpoint (QPS, P50/P95 latency, route distribution, abstention rate, faithfulness histogram)

## v0.5.0 — LLM-as-a-Judge & Interactive Web Playground
- [ ] Add calibrated LLM-as-a-Judge evaluator + failure taxonomy analyzer (retrieval miss vs. grading error vs. citation hallucination)
- [ ] Add lightweight single-page Web UI served from FastAPI to inspect live SSE traces, per-stage retrieval ranks, and HITL tool approvals
- [ ] Expand golden eval benchmark to 50+ bilingual (EN + ZH) enterprise cases with adversarial prompt-injection tests
