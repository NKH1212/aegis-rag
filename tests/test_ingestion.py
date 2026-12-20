"""Unit tests for heading-aware Markdown ingestion and deduplication."""

from pathlib import Path

import pytest

from aegis_rag.ingestion.chunker import HeadingAwareChunker, load_markdown_directory
from aegis_rag.models import Document


def test_heading_aware_chunker_preserves_hierarchy_and_deduplicates() -> None:
    content = """# Cloud Platform

## Multi-Region
Active-active control plane runs in us-east-1 and eu-central-1.

### Failover RPO
Tier-0 services enforce RPO under 5 seconds via Raft consensus.

### Failover RPO
Tier-0 services enforce RPO under 5 seconds via Raft consensus.
"""
    doc = Document(doc_id="arch", title="Cloud Platform", content=content, tenant_id="acme")
    chunker = HeadingAwareChunker(chunk_size=300, chunk_overlap=50)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].heading_path == "Cloud Platform > Multi-Region"
    assert chunks[1].heading_path == "Cloud Platform > Multi-Region > Failover RPO"
    assert all(c.tenant_id == "acme" for c in chunks)
    assert chunks[0].chunk_id == "arch#0"
    assert chunks[1].chunk_id == "arch#1"


def test_chunker_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        HeadingAwareChunker(chunk_size=200, chunk_overlap=200)


def test_load_enterprise_kb_directory() -> None:
    kb_dir = Path("data/enterprise_kb")
    docs = load_markdown_directory(kb_dir)
    assert len(docs) >= 6
    doc_ids = {d.doc_id for d in docs}
    assert {"cloud_architecture", "incident_runbook", "security_compliance", "api_gateway_spec"} <= doc_ids
