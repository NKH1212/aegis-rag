"""Tests for Adaptive Query Router, HITL Tool Registry, CRAG Loop, and Hallucination Guardrail."""

from pathlib import Path

import pytest

from aegis_rag.agent.guardrails import HallucinationGuardrail
from aegis_rag.agent.orchestrator import AgenticRAGOrchestrator
from aegis_rag.agent.router import AdaptiveQueryRouter
from aegis_rag.agent.tools import ToolRegistry
from aegis_rag.config import Settings
from aegis_rag.ingestion.chunker import HeadingAwareChunker, load_markdown_directory
from aegis_rag.models import Chunk, QueryRequest, RetrievedChunk, RouteType
from aegis_rag.observability.tracer import TraceStore
from aegis_rag.retrieval.hybrid import HybridRetriever


def _make_orchestrator(tmp_path: Path) -> AgenticRAGOrchestrator:
    settings = Settings(trace_path=tmp_path / "traces.jsonl")
    chunker = HeadingAwareChunker()
    retriever = HybridRetriever()
    docs = load_markdown_directory(Path("data/enterprise_kb"))
    retriever.add_chunks([c for d in docs for c in chunker.chunk_document(d)])
    return AgenticRAGOrchestrator(
        retriever=retriever,
        settings=settings,
        tracer_store=TraceStore(jsonl_path=settings.trace_path),
    )


def test_adaptive_router_routes_all_four_intents() -> None:
    router = AdaptiveQueryRouter()
    assert router.route("Hello!").route == RouteType.DIRECT
    assert router.route("Check ticket INC-2026-1042").route == RouteType.TOOL_CALL
    assert router.route("Calculate downtime budget for 99.95% SLA over 30 days").route == RouteType.TOOL_CALL
    multi = router.route("Compare Free Tier and Enterprise Tier rate limits")
    assert multi.route == RouteType.MULTI_HOP_RAG
    assert len(multi.sub_queries) == 2
    assert router.route("How often are KMS keys rotated?").route == RouteType.RAG


def test_tool_registry_enforces_hitl_approval_and_pydantic_validation() -> None:
    registry = ToolRegistry()

    # Blocked without human approval
    blocked = registry.execute(
        "trigger_failover_drill",
        {"region": "ap-east-1", "reason": "Quarterly resilience test"},
        approved=False,
    )
    assert not blocked.success
    assert blocked.requires_approval
    assert blocked.approval_status == "pending_human_approval"

    # Allowed once approved
    allowed = registry.execute(
        "trigger_failover_drill",
        {"region": "ap-east-1", "reason": "Quarterly resilience test"},
        approved=True,
    )
    assert allowed.success
    assert allowed.approval_status == "approved"

    # Invalid Pydantic schema rejected cleanly
    invalid = registry.execute("check_incident_ticket", {"ticket_id": "BAD-ID"})
    assert not invalid.success
    assert invalid.error is not None and "validation failed" in invalid.error.lower()


def test_hallucination_guardrail_flags_fabricated_citations_and_ungrounded_claims() -> None:
    guardrail = HallucinationGuardrail(faithfulness_threshold=0.5)
    chunk = Chunk(
        chunk_id="security_compliance#0",
        doc_id="security_compliance",
        title="Security",
        heading_path="Encryption",
        content="Customer Master Keys rotate every 90 days using AES-256-GCM.",
        content_hash="abc123",
    )
    retrieved = [RetrievedChunk(chunk=chunk, score=0.9)]

    good = guardrail.verify(
        "Customer Master Keys rotate every 90 days using AES-256-GCM. [security_compliance#0]",
        retrieved,
    )
    assert good.passed
    assert good.valid_cited_ids == ["security_compliance#0"]
    assert good.invalid_cited_ids == []

    bad = guardrail.verify(
        "Quantum dragons encrypt mars colonies daily. [fabricated_doc#99]",
        retrieved,
    )
    assert not bad.passed
    assert bad.invalid_cited_ids == ["fabricated_doc#99"]
    assert len(bad.unsupported_claims) >= 1


@pytest.mark.asyncio
async def test_orchestrator_abstains_on_unanswerable_and_gates_write_tool(tmp_path: Path) -> None:
    orch = _make_orchestrator(tmp_path)

    abstain_resp = await orch.run(
        QueryRequest(query="What is the recipe for authentic Sichuan mapo tofu?")
    )
    assert abstain_resp.abstained is True
    assert abstain_resp.trace.retry_count == orch.settings.max_rewrite_retries

    write_blocked = await orch.run(
        QueryRequest(query="Trigger failover drill in us-east-1 for quarterly game day")
    )
    assert write_blocked.route == RouteType.TOOL_CALL
    assert write_blocked.tool_result is not None
    assert write_blocked.tool_result.requires_approval is True
    assert write_blocked.tool_result.success is False

    write_approved = await orch.run(
        QueryRequest(
            query="Trigger failover drill in us-east-1 for quarterly game day",
            approve_write_tools=True,
        )
    )
    assert write_approved.tool_result is not None
    assert write_approved.tool_result.success is True
