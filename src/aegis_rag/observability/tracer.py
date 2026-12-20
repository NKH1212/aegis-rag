"""Correlated span tracing and JSONL trace storage for request observability."""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from aegis_rag.models import ExecutionTrace, RetrievalMode, RouteType, TraceSpan


class TraceBuilder:
    """Collects stage-by-stage timing spans for a single query execution."""

    def __init__(
        self,
        query: str,
        *,
        tenant_id: str = "default",
        retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
    ) -> None:
        self.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        self._start = time.perf_counter()
        self.trace = ExecutionTrace(
            trace_id=self.trace_id,
            tenant_id=tenant_id,
            query=query,
            retrieval_mode=retrieval_mode,
        )

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        """Measure execution time of a pipeline stage and attach structured attributes."""
        attrs: dict[str, Any] = dict(attributes)
        t0 = time.perf_counter()
        try:
            yield attrs
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self.trace.spans.append(
                TraceSpan(name=name, duration_ms=elapsed_ms, attributes=attrs)
            )

    def set_route(self, route: RouteType) -> None:
        self.trace.route = route

    def finalize(
        self,
        *,
        abstained: bool = False,
        faithfulness_score: float = 1.0,
        retry_count: int = 0,
        rewritten_queries: list[str] | None = None,
    ) -> ExecutionTrace:
        self.trace.abstained = abstained
        self.trace.faithfulness_score = round(faithfulness_score, 4)
        self.trace.retry_count = retry_count
        if rewritten_queries:
            self.trace.rewritten_queries = rewritten_queries
        self.trace.total_duration_ms = round((time.perf_counter() - self._start) * 1000.0, 3)
        return self.trace


class TraceStore:
    """In-memory ring buffer + optional JSONL file sink for execution traces."""

    def __init__(self, jsonl_path: Path | None = None, max_memory: int = 500) -> None:
        self.jsonl_path = jsonl_path
        self._order: deque[str] = deque(maxlen=max_memory)
        self._traces: dict[str, ExecutionTrace] = {}

    def record(self, trace: ExecutionTrace) -> None:
        if len(self._order) == self._order.maxlen and self._order:
            evicted = self._order[0]
            self._traces.pop(evicted, None)
        self._order.append(trace.trace_id)
        self._traces[trace.trace_id] = trace

        if self.jsonl_path is not None:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(trace.model_dump_json() + "\n")

    def get(self, trace_id: str) -> ExecutionTrace | None:
        return self._traces.get(trace_id)

    def recent(self, limit: int = 20) -> list[ExecutionTrace]:
        ids = list(self._order)[-limit:]
        return [self._traces[tid] for tid in reversed(ids) if tid in self._traces]
