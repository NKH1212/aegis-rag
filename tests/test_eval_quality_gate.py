"""CI quality regression gate running the full golden evaluation dataset."""

from pathlib import Path

import pytest

from aegis_rag.api.app import AegisContainer
from aegis_rag.config import Settings
from aegis_rag.evaluation.runner import evaluate_mode, load_eval_dataset, run_ablation_suite
from aegis_rag.models import RetrievalMode


@pytest.mark.asyncio
async def test_golden_eval_quality_gates(tmp_path: Path) -> None:
    settings = Settings(trace_path=tmp_path / "eval_traces.jsonl")
    container = AegisContainer(settings=settings, autoload_kb=True)
    samples = load_eval_dataset(Path("evals/golden_dataset.jsonl"))

    metrics = await evaluate_mode(
        container.orchestrator,
        samples,
        mode=RetrievalMode.HYBRID_RERANK,
    )

    assert metrics.hit_at_k >= 0.90, f"Hit@5 regressed: {metrics.hit_at_k}"
    assert metrics.mrr >= 0.85, f"MRR regressed: {metrics.mrr}"
    assert metrics.route_accuracy >= 0.95, f"Route accuracy regressed: {metrics.route_accuracy}"
    assert metrics.citation_validity >= 0.95, f"Citation validity regressed: {metrics.citation_validity}"
    assert metrics.abstention_accuracy >= 0.95, f"Abstention accuracy regressed: {metrics.abstention_accuracy}"
    assert metrics.avg_faithfulness >= 0.70, f"Faithfulness regressed: {metrics.avg_faithfulness}"


@pytest.mark.asyncio
async def test_four_way_ablation_suite_completes(tmp_path: Path) -> None:
    settings = Settings(trace_path=tmp_path / "ablation_traces.jsonl")
    container = AegisContainer(settings=settings, autoload_kb=True)
    samples = load_eval_dataset(Path("evals/golden_dataset.jsonl"))

    reports = await run_ablation_suite(container.orchestrator, samples)
    assert len(reports) == 4
    modes = [r.mode for r in reports]
    assert modes == [
        RetrievalMode.BM25,
        RetrievalMode.DENSE,
        RetrievalMode.HYBRID,
        RetrievalMode.HYBRID_RERANK,
    ]
