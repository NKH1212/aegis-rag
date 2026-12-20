# Enterprise RAG Operations and Evaluation Guide

## Hybrid Retrieval and Reranking Pipeline

Production RAG deployments combine sparse Okapi BM25 lexical search (for exact identifiers, error codes, and acronyms like `HTTP 429` or `AES-256-GCM`) with dense semantic vector retrieval. The candidate lists are merged via Reciprocal Rank Fusion (RRF) with smoothing constant `k=60`, then narrowed from Top-12 to Top-5 by a second-stage reranker.

## Hallucination Guardrails and Calibrated Abstention

Before answer generation, a Corrective RAG (CRAG) relevance grader filters noisy chunks and rewrites queries up to 2 times when evidence quality is low. If no chunk passes the relevance threshold after retries, the system abstains rather than fabricating an answer.

After generation, a citation verifier ensures every `[chunk_id]` references an actual retrieved chunk and checks sentence-level claim faithfulness.

## Continuous Evaluation Quality Gates

Every retrieval parameter or prompt change is gated in CI against a versioned golden dataset measuring Hit@K, Recall@K, MRR, nDCG@K, Citation Validity, Faithfulness, and Abstention Accuracy. Pull requests that regress Hit@5 below 0.85 or Citation Validity below 0.95 are blocked automatically.
