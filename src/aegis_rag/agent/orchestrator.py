"""End-to-end Agentic RAG Orchestrator with CRAG reflection, tool calling, and SSE streaming."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from aegis_rag.agent.guardrails import HallucinationGuardrail, RetrievalGrader
from aegis_rag.agent.router import AdaptiveQueryRouter
from aegis_rag.agent.tools import ToolRegistry
from aegis_rag.config import Settings, get_settings
from aegis_rag.llm.provider import LLMProvider, OfflineGroundedLLM, OpenAICompatibleLLM
from aegis_rag.models import (
    CitationCheck,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    RouteType,
)
from aegis_rag.observability.tracer import TraceBuilder, TraceStore
from aegis_rag.retrieval.hybrid import HybridRetriever

ABSTENTION_MESSAGE = (
    "I cannot verify an answer to this question from the indexed enterprise knowledge base "
    "(insufficient relevant evidence after retrieval grading)."
)


class AgenticRAGOrchestrator:
    """Coordinates Adaptive Routing, Multi-Hop Hybrid Retrieval, CRAG Reflection, Tools, and Guardrails."""

    def __init__(
        self,
        retriever: HybridRetriever,
        *,
        settings: Settings | None = None,
        llm: LLMProvider | None = None,
        router: AdaptiveQueryRouter | None = None,
        tools: ToolRegistry | None = None,
        tracer_store: TraceStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever
        self.llm = llm or self._build_default_llm(self.settings)
        self.router = router or AdaptiveQueryRouter()
        self.tools = tools or ToolRegistry()
        self.grader = RetrievalGrader(relevance_threshold=self.settings.relevance_threshold)
        self.guardrail = HallucinationGuardrail(
            faithfulness_threshold=self.settings.faithfulness_threshold
        )
        self.trace_store = tracer_store or TraceStore(jsonl_path=self.settings.trace_path)

    @staticmethod
    def _build_default_llm(settings: Settings) -> LLMProvider:
        if settings.llm_provider == "openai" and settings.llm_api_key:
            return OpenAICompatibleLLM(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                timeout=settings.llm_timeout_seconds,
            )
        return OfflineGroundedLLM()

    async def run(self, request: QueryRequest) -> QueryResponse:
        """Execute the full Agentic RAG pipeline and persist a structured ExecutionTrace."""
        tb = TraceBuilder(
            request.query,
            tenant_id=request.tenant_id,
            retrieval_mode=request.retrieval_mode,
        )

        # 1. Adaptive Routing
        with tb.span("route") as attrs:
            decision = self.router.route(request.query)
            tb.set_route(decision.route)
            attrs["route"] = decision.route.value
            attrs["confidence"] = decision.confidence
            attrs["reason"] = decision.reason

        # Fast-path: Direct LLM
        if decision.route == RouteType.DIRECT:
            with tb.span("generate_direct"):
                answer = await self.llm.generate_direct(request.query)
            trace = tb.finalize(abstained=False, faithfulness_score=1.0)
            self.trace_store.record(trace)
            return QueryResponse(
                trace_id=trace.trace_id,
                query=request.query,
                answer=answer,
                route=decision.route,
                abstained=False,
                trace=trace,
            )

        # Fast-path: Structured Tool Call (with HITL approval gate)
        if decision.route == RouteType.TOOL_CALL and decision.tool_name:
            with tb.span("tool_execute", tool_name=decision.tool_name) as attrs:
                tool_res = self.tools.execute(
                    decision.tool_name,
                    decision.tool_args,
                    approved=request.approve_write_tools,
                )
                attrs["success"] = tool_res.success
                attrs["approval_status"] = tool_res.approval_status

            if tool_res.requires_approval and not tool_res.success:
                answer = (
                    f"Human approval required before executing `{tool_res.tool_name}` "
                    f"with arguments {tool_res.arguments}. Re-submit with `approve_write_tools=true`."
                )
            elif tool_res.success:
                answer = self._format_tool_answer(tool_res.tool_name, tool_res.output)
            else:
                answer = f"Tool execution failed for `{tool_res.tool_name}`: {tool_res.error}"

            trace = tb.finalize(abstained=False, faithfulness_score=1.0)
            self.trace_store.record(trace)
            return QueryResponse(
                trace_id=trace.trace_id,
                query=request.query,
                answer=answer,
                route=decision.route,
                abstained=False,
                tool_result=tool_res,
                trace=trace,
            )

        # 2. Retrieval + Corrective RAG (CRAG) Self-Correction Loop
        top_k = request.top_k or self.settings.retrieval_top_k
        rerank_top_n = self.settings.rerank_top_n
        queries = decision.sub_queries or [request.query]
        rewritten_queries: list[str] = []
        retries = 0
        relevant_chunks: list[RetrievedChunk] = []
        latest_graded: list[RetrievedChunk] = []

        for attempt in range(self.settings.max_rewrite_retries + 1):
            with tb.span("retrieve", attempt=attempt, num_queries=len(queries)) as attrs:
                candidates = await self._retrieve_for_queries(
                    queries=queries,
                    request=request,
                    top_k=top_k,
                    rerank_top_n=rerank_top_n,
                )
                attrs["candidate_count"] = len(candidates)

            with tb.span("grade_documents", attempt=attempt) as attrs:
                relevant_chunks, latest_graded = self.grader.grade(request.query, candidates)
                attrs["relevant_count"] = len(relevant_chunks)

            if relevant_chunks:
                break

            if attempt < self.settings.max_rewrite_retries:
                retries += 1
                with tb.span("rewrite_query", attempt=retries) as attrs:
                    rewritten = await self.llm.rewrite_query(request.query, retries)
                    rewritten_queries.append(rewritten)
                    queries = [rewritten]
                    attrs["rewritten_query"] = rewritten

        # 3. Calibrated Abstention if no grounded evidence survived grading
        if not relevant_chunks:
            trace = tb.finalize(
                abstained=True,
                faithfulness_score=1.0,
                retry_count=retries,
                rewritten_queries=rewritten_queries,
            )
            self.trace_store.record(trace)
            return QueryResponse(
                trace_id=trace.trace_id,
                query=request.query,
                answer=ABSTENTION_MESSAGE,
                route=decision.route,
                abstained=True,
                citation_check=CitationCheck(faithfulness_score=1.0, passed=True),
                retrieved_chunks=latest_graded,
                trace=trace,
            )

        # 4. Grounded Generation + Post-Generation Hallucination Guardrail
        with tb.span("generate_grounded", context_chunks=len(relevant_chunks)):
            answer = await self.llm.generate_grounded(request.query, relevant_chunks)

        with tb.span("hallucination_check", pass_num=1) as attrs:
            check = self.guardrail.verify(answer, relevant_chunks)
            attrs["faithfulness_score"] = check.faithfulness_score
            attrs["passed"] = check.passed
            attrs["invalid_citations"] = check.invalid_cited_ids

        # One bounded self-correction regeneration pass if hallucination guardrail failed
        if not check.passed:
            with tb.span("self_correct_generate"):
                answer = await self.llm.generate_grounded(
                    request.query, relevant_chunks, strict_mode=True
                )
            with tb.span("hallucination_check", pass_num=2) as attrs:
                check = self.guardrail.verify(answer, relevant_chunks)
                attrs["faithfulness_score"] = check.faithfulness_score
                attrs["passed"] = check.passed
            if check.invalid_cited_ids:
                answer = self.guardrail.strip_invalid_citations(answer, check.invalid_cited_ids)

        citations = [
            {
                "chunk_id": item.chunk.chunk_id,
                "doc_id": item.chunk.doc_id,
                "title": item.chunk.title,
                "heading_path": item.chunk.heading_path,
                "score": item.score,
                "stage_ranks": item.stage_ranks.model_dump(),
            }
            for item in relevant_chunks
            if item.chunk.chunk_id in check.valid_cited_ids or not check.valid_cited_ids
        ]

        trace = tb.finalize(
            abstained=False,
            faithfulness_score=check.faithfulness_score,
            retry_count=retries,
            rewritten_queries=rewritten_queries,
        )
        self.trace_store.record(trace)

        return QueryResponse(
            trace_id=trace.trace_id,
            query=request.query,
            answer=answer,
            route=decision.route,
            abstained=False,
            citations=citations,
            citation_check=check,
            retrieved_chunks=relevant_chunks,
            trace=trace,
        )

    async def stream(self, request: QueryRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield structured Server-Sent Event payloads for real-time observability."""
        yield {"event": "status", "data": {"stage": "routing", "query": request.query}}
        response = await self.run(request)
        yield {
            "event": "trace",
            "data": {
                "trace_id": response.trace_id,
                "route": response.route.value,
                "spans": [s.model_dump() for s in response.trace.spans],
                "abstained": response.abstained,
                "faithfulness_score": response.citation_check.faithfulness_score,
            },
        }
        yield {
            "event": "answer",
            "data": {
                "answer": response.answer,
                "citations": response.citations,
                "tool_result": response.tool_result.model_dump() if response.tool_result else None,
            },
        }
        yield {"event": "done", "data": {"trace_id": response.trace_id}}

    async def _retrieve_for_queries(
        self,
        *,
        queries: list[str],
        request: QueryRequest,
        top_k: int,
        rerank_top_n: int,
    ) -> list[RetrievedChunk]:
        """Run single or parallel multi-hop retrieval and merge unique chunks by best score."""
        if len(queries) == 1:
            return self.retriever.retrieve(
                queries[0],
                mode=request.retrieval_mode,
                top_k=top_k,
                rerank_top_n=rerank_top_n,
                tenant_id=request.tenant_id,
                metadata_filter=request.metadata_filter,
            )

        async def _single(q: str) -> list[RetrievedChunk]:
            return await asyncio.to_thread(
                self.retriever.retrieve,
                q,
                mode=request.retrieval_mode,
                top_k=top_k,
                rerank_top_n=rerank_top_n,
                tenant_id=request.tenant_id,
                metadata_filter=request.metadata_filter,
            )

        batches = await asyncio.gather(*[_single(q) for q in queries])
        merged: dict[str, RetrievedChunk] = {}
        for batch in batches:
            for item in batch:
                cid = item.chunk.chunk_id
                if cid not in merged or item.score > merged[cid].score:
                    merged[cid] = item

        ordered = sorted(merged.values(), key=lambda x: x.score, reverse=True)
        return ordered[: max(rerank_top_n, len(queries) * 2)]

    @staticmethod
    def _format_tool_answer(tool_name: str, output: Any) -> str:
        if tool_name == "calculate_sla_downtime" and isinstance(output, dict):
            return (
                f"For {output['availability_percent']}% SLA over {output['period_days']} days, "
                f"the maximum allowed downtime budget is {output['allowed_downtime_minutes']} minutes "
                f"({output['allowed_downtime_seconds']} seconds)."
            )
        if tool_name == "check_incident_ticket" and isinstance(output, dict):
            if not output.get("found"):
                return str(output.get("message", "Ticket not found."))
            return (
                f"Incident {output['ticket_id']} ({output['severity']}) on `{output['service']}` "
                f"is currently **{output['status']}** (owner: {output['owner']}). "
                f"Summary: {output['summary']}"
            )
        if tool_name == "trigger_failover_drill" and isinstance(output, dict):
            return str(output.get("message", f"Executed {tool_name}: {output}"))
        return f"Tool `{tool_name}` completed with output: {output}"
