# AegisRAG Architecture & Design Decisions

## 1. End-to-End Request Lifecycle

```mermaid
flowchart TD
    Q["User Query (with tenant_id)"] --> R["Adaptive Query Router"]
    R -->|Greeting / Simple| D["Direct Fast-Path LLM"]
    R -->|Ticket / SLA / Write Op| T["Typed Tool Registry (Pydantic)"]
    T -->|High-Risk Write & Unapproved| HITL["Pending Human Approval Gate"]
    T -->|Read or Approved Write| TF["Structured Tool Response"]

    R -->|Single-Hop| RET["Hybrid Retriever (Tenant-Isolated)"]
    R -->|Comparative / Multi-Entity| DEC["Sub-Query Decomposer"] --> PAR["Parallel Hybrid Retrieval"] --> MERGE["Score-Max Deduplication"]

    RET --> GRADE["CRAG Retrieval Grader"]
    MERGE --> GRADE

    GRADE -->|Relevant Chunks = 0 & Retries Left| RW["Query Rewriter / Acronym Expander"] --> RET
    GRADE -->|Relevant Chunks = 0 & Retries Exhausted| ABS["Calibrated Abstention"]
    GRADE -->|Relevant Chunks >= 1| GEN["Grounded Generator ([chunk_id] citations)"]

    GEN --> HAL["Post-Gen Hallucination & Citation Guardrail"]
    HAL -->|Invalid Citation or Low Faithfulness| SC["Strict Self-Correction Pass (max 1)"] --> OUT["QueryResponse + ExecutionTrace"]
    HAL -->|Passed| OUT
    D --> OUT
    HITL --> OUT
    TF --> OUT
    ABS --> OUT
```

## 2. Why Each Engineering Decision Matters

### 2.1 Heading-Aware Chunking + Content-Hash Deduplication
Naive fixed-character splitting destroys Markdown section hierarchy and detaches numbers (e.g., `4 minutes` or `90 days`) from the heading explaining what they apply to. `HeadingAwareChunker` tracks an ancestor heading stack (`Cloud Platform Architecture > Multi-Region Failover Targets (RPO and RTO)`) and prepends the breadcrumb to every chunk, dramatically improving both lexical BM25 precision and LLM grounding.

### 2.2 Hybrid Retrieval (Okapi BM25 + Dense) with Weighted RRF
- **BM25 (`k1=1.5, b=0.75`)** excels on exact identifiers (`HTTP 429`, `AES-256-GCM`, `INC-2026-1042`, `RPO/RTO`) where pure dense embeddings often drift.
- **Dense Cosine Retrieval** captures subword morphological variants and broader topical similarity.
- **Reciprocal Rank Fusion (RRF)**:
  $$\text{RRF}(d) = w_{\text{bm25}} \cdot \frac{1}{k + r_{\text{bm25}}(d)} + w_{\text{dense}} \cdot \frac{1}{k + r_{\text{dense}}(d)}$$
  Because BM25 scores (unbounded) and cosine similarities (`[-1, 1]`) live on incompatible scales, rank-based RRF (`k=60`) fuses them robustly without brittle min-max normalization.
- **Per-Stage Rank Lineage (`StageRanks`)**: Every returned chunk preserves `bm25_rank`, `dense_rank`, `rrf_rank`, and `rerank_rank` so retrieval failures can be diagnosed immediately.

### 2.3 Two-Stage Reranking (Top-12 -> Top-5)
Recall and precision have opposing objectives. First-stage hybrid retrieval casts a wide net (Top-12), while the second-stage reranker scores query-chunk pairs jointly (IDF-weighted coverage, heading alignment, token span proximity, or remote Cross-Encoder API) to feed only the 5 sharpest chunks into the LLM context window.

### 2.4 Multi-Tenant Isolation at the Retrieval Layer
In enterprise RAG, filtering tenants *after* LLM generation is a critical security bug. `matches_filters()` enforces `chunk.tenant_id == request.tenant_id` inside both `BM25Index.search()` and `DenseVectorIndex.search()` so cross-tenant chunks never enter RRF, reranking, or prompt context.

### 2.5 Bounded Corrective RAG (CRAG) + Calibrated Abstention
Unbounded agent loops burn latency and token budgets. AegisRAG caps query rewrites at `AEGIS_MAX_REWRITE_RETRIES=2`. If no chunk exceeds `relevance_threshold`, the orchestrator abstains deterministically instead of passing weak context to the LLM and risking confident hallucination.

### 2.6 Human-in-the-Loop (HITL) Approval Gate for Write Tools
Read-only tools (`calculate_sla_downtime`, `check_incident_ticket`) execute immediately after Pydantic validation. High-risk write tools (`trigger_failover_drill`) are flagged `requires_approval=True` and halt with `pending_human_approval` until an explicit approval token/flag is provided.
