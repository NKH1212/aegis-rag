"""Adaptive Query Router: dispatches queries across Direct, Tool Call, Single-Hop RAG, and Multi-Hop RAG."""

from __future__ import annotations

import re

from aegis_rag.models import RouteDecision, RouteType

_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|good morning|good afternoon|who are you|你好|您好|你是谁)[\s!?.。！？]*$",
    re.IGNORECASE,
)
_TICKET_RE = re.compile(r"\b(INC-\d{4}-\d{4})\b", re.IGNORECASE)
_SLA_CALC_RE = re.compile(r"(99\.\d{1,3})\s*%")
_DAYS_RE = re.compile(r"(\d{1,3})\s*(?:days?|天)", re.IGNORECASE)
_FAILOVER_WRITE_RE = re.compile(
    r"(trigger|execute|run|start|触发|执行).*(failover\s+drill|故障演练)",
    re.IGNORECASE,
)
_REGION_RE = re.compile(r"\b((?:us|eu|ap|cn)-[a-z]+-\d)\b", re.IGNORECASE)
_MULTI_HOP_MARKERS = (
    "compare",
    "difference between",
    "differences between",
    "versus",
    " vs ",
    "both ",
    "contrast",
    "对比",
    "区别",
    "分别",
    "同时",
)


class AdaptiveQueryRouter:
    """Classifies user intent and decomposes multi-hop analytical queries.

    Routing policy:
    1. `DIRECT`: greetings / capability probes (bypasses retrieval for <5ms latency).
    2. `TOOL_CALL`: structured live-data or calculation requests (incident lookup, SLA math, failover drill).
    3. `MULTI_HOP_RAG`: comparative or multi-faceted questions decomposed into parallel sub-queries.
    4. `RAG`: standard knowledge-base retrieval with CRAG self-correction.
    """

    def route(self, query: str) -> RouteDecision:
        cleaned = query.strip()
        lowered = cleaned.lower()

        # 1. Direct fast-path
        if _GREETING_RE.match(cleaned):
            return RouteDecision(
                route=RouteType.DIRECT,
                confidence=0.98,
                reason="Greeting or identity probe; no external retrieval required.",
            )

        # 2. Structured Tool Calls
        if _FAILOVER_WRITE_RE.search(cleaned):
            region_match = _REGION_RE.search(cleaned)
            region = region_match.group(1).lower() if region_match else "ap-east-1"
            return RouteDecision(
                route=RouteType.TOOL_CALL,
                confidence=0.95,
                reason="Detected high-risk failover drill write command; routing to HITL-gated tool.",
                tool_name="trigger_failover_drill",
                tool_args={"region": region, "reason": cleaned[:160]},
            )

        ticket_match = _TICKET_RE.search(cleaned)
        if ticket_match:
            return RouteDecision(
                route=RouteType.TOOL_CALL,
                confidence=0.97,
                reason="Detected live incident ticket identifier; routing to ticketing tool.",
                tool_name="check_incident_ticket",
                tool_args={"ticket_id": ticket_match.group(1).upper()},
            )

        sla_match = _SLA_CALC_RE.search(cleaned)
        if sla_match and any(
            kw in lowered for kw in ("downtime", "budget", "calculate", "minutes", "停机", "计算", "可用性")
        ):
            days_match = _DAYS_RE.search(cleaned)
            days = int(days_match.group(1)) if days_match else 30
            return RouteDecision(
                route=RouteType.TOOL_CALL,
                confidence=0.93,
                reason="Detected SLA availability downtime calculation; routing to deterministic calculator.",
                tool_name="calculate_sla_downtime",
                tool_args={
                    "availability_percent": float(sla_match.group(1)),
                    "period_days": days,
                },
            )

        # 3. Multi-hop decomposition for comparative or compound questions
        if any(marker in lowered for marker in _MULTI_HOP_MARKERS):
            sub_queries = self._decompose_multi_hop(cleaned)
            if len(sub_queries) >= 2:
                return RouteDecision(
                    route=RouteType.MULTI_HOP_RAG,
                    confidence=0.88,
                    reason="Detected comparative or multi-entity query; decomposing into parallel sub-queries.",
                    sub_queries=sub_queries,
                )

        # 4. Default single-hop Agentic RAG
        return RouteDecision(
            route=RouteType.RAG,
            confidence=0.90,
            reason="Knowledge-base question routed to hybrid retrieval + reranking pipeline.",
            sub_queries=[cleaned],
        )

    @staticmethod
    def _decompose_multi_hop(query: str) -> list[str]:
        """Split comparative/compound queries into focused sub-queries."""
        # Pattern: "Compare X and Y" / "difference between X and Y" / "X vs Y"
        patterns = [
            re.compile(r"(?:compare|difference[s]? between|contrast)\s+(.+?)\s+(?:and|vs\.?|versus)\s+(.+?)[\?？.]?$", re.IGNORECASE),
            re.compile(r"(.+?)\s+(?:vs\.?|versus|对比|和)\s+(.+?)(?:的区别|有什么区别|差异)?[\?？.]?$", re.IGNORECASE),
        ]
        for pattern in patterns:
            m = pattern.search(query.strip())
            if m:
                left = m.group(1).strip(" ,;:")
                right = m.group(2).strip(" ,;:")
                if len(left) >= 3 and len(right) >= 3:
                    return [left, right]

        # Fallback: split on conjunctions with explicit question clauses
        parts = [p.strip() for p in re.split(r"\band also\b|\band\b|；|;", query, flags=re.IGNORECASE) if len(p.strip()) >= 8]
        if len(parts) >= 2:
            return parts[:3]
        return [query]
