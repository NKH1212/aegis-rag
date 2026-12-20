"""Document ingestion and heading-aware chunking pipeline."""

from aegis_rag.ingestion.chunker import HeadingAwareChunker, load_markdown_directory

__all__ = ["HeadingAwareChunker", "load_markdown_directory"]
