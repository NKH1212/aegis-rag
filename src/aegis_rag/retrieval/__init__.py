"""Hybrid retrieval subpackage (BM25, Dense, RRF Fusion, Reranker)."""

from aegis_rag.retrieval.bm25 import BM25Index
from aegis_rag.retrieval.dense import (
    DenseVectorIndex,
    LocalHashedTFIDFEmbedder,
    OpenAIEmbeddingProvider,
)
from aegis_rag.retrieval.fusion import rrf_fuse
from aegis_rag.retrieval.hybrid import HybridRetriever
from aegis_rag.retrieval.reranker import CrossEncoderAPIReranker, LexicalSemanticCrossScorer

__all__ = [
    "BM25Index",
    "CrossEncoderAPIReranker",
    "DenseVectorIndex",
    "HybridRetriever",
    "LexicalSemanticCrossScorer",
    "LocalHashedTFIDFEmbedder",
    "OpenAIEmbeddingProvider",
    "rrf_fuse",
]
