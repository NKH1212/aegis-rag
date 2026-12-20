"""Integration tests for FastAPI endpoints including ingest, query, SSE stream, traces, and eval."""

from pathlib import Path

from fastapi.testclient import TestClient

from aegis_rag.api.app import create_app
from aegis_rag.config import Settings


def _build_client(tmp_path: Path) -> TestClient:
    settings = Settings(trace_path=tmp_path / "api_traces.jsonl")
    app = create_app(settings=settings, autoload_kb=True)
    return TestClient(app)


def test_health_and_tools_endpoints(tmp_path: Path) -> None:
    client = _build_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] > 0

    tools_resp = client.get("/api/v1/tools")
    assert tools_resp.status_code == 200
    names = {t["name"] for t in tools_resp.json()["tools"]}
    assert {"calculate_sla_downtime", "check_incident_ticket", "trigger_failover_drill"} <= names


def test_ingest_query_and_trace_lookup(tmp_path: Path) -> None:
    client = _build_client(tmp_path)

    ingest_resp = client.post(
        "/api/v1/ingest",
        json={
            "documents": [
                {
                    "doc_id": "custom_policy",
                    "title": "Custom Tenant Policy",
                    "content": "# On-Call Stipend\nEngineers on primary rotation receive a $500 weekly stipend.",
                    "tenant_id": "tenant_custom",
                }
            ]
        },
    )
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["indexed_chunks"] >= 1

    query_resp = client.post(
        "/api/v1/query",
        json={
            "query": "What is the weekly stipend for engineers on primary rotation?",
            "tenant_id": "tenant_custom",
        },
    )
    assert query_resp.status_code == 200
    data = query_resp.json()
    assert data["abstained"] is False
    assert "$500" in data["answer"]
    assert data["citation_check"]["passed"] is True

    trace_resp = client.get(f"/api/v1/traces/{data['trace_id']}")
    assert trace_resp.status_code == 200
    assert trace_resp.json()["trace_id"] == data["trace_id"]


def test_sse_streaming_endpoint(tmp_path: Path) -> None:
    client = _build_client(tmp_path)
    resp = client.post(
        "/api/v1/query/stream",
        json={"query": "What are the Tier-0 failover RPO and RTO targets?"},
    )
    assert resp.status_code == 200
    text = resp.text
    assert "event: status" in text
    assert "event: trace" in text
    assert "event: answer" in text
    assert "event: done" in text
