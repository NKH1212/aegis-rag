"""Command-line interface for AegisRAG (query, eval, serve)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import click
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from aegis_rag.api.app import AegisContainer
from aegis_rag.evaluation.runner import (
    format_ablation_markdown,
    load_eval_dataset,
    run_ablation_suite,
)
from aegis_rag.models import QueryRequest, RetrievalMode

console = Console()


@click.group()
def cli() -> None:
    """AegisRAG — Enterprise Agentic RAG CLI."""


@cli.command("query")
@click.argument("question")
@click.option("--kb-dir", type=click.Path(path_type=Path), default=Path("data/enterprise_kb"))
@click.option(
    "--mode",
    type=click.Choice([m.value for m in RetrievalMode]),
    default=RetrievalMode.HYBRID_RERANK.value,
)
@click.option("--tenant", default="default", help="Tenant namespace ID.")
@click.option("--show-chunks", is_flag=True, help="Display per-stage rank lineage for chunks.")
@click.option("--approve-write", is_flag=True, help="Approve high-risk write tool execution.")
def query_cmd(
    question: str,
    kb_dir: Path,
    mode: str,
    tenant: str,
    show_chunks: bool,
    approve_write: bool,
) -> None:
    """Run an end-to-end Agentic RAG query from the terminal."""
    container = AegisContainer(autoload_kb=False)
    if kb_dir.exists():
        container.ingest_directory(kb_dir, tenant_id=tenant)

    req = QueryRequest(
        query=question,
        tenant_id=tenant,
        retrieval_mode=RetrievalMode(mode),
        approve_write_tools=approve_write,
    )
    resp = asyncio.run(container.orchestrator.run(req))

    console.print(
        Panel(
            resp.answer,
            title=f"AegisRAG | route={resp.route.value} | abstained={resp.abstained} | faithfulness={resp.citation_check.faithfulness_score:.2f}",
            subtitle=f"trace={resp.trace_id} | {resp.trace.total_duration_ms:.1f} ms",
        )
    )

    if show_chunks and resp.retrieved_chunks:
        table = Table(title="Retrieved Chunks & Stage Rank Lineage")
        table.add_column("Chunk ID", style="cyan")
        table.add_column("BM25", justify="right")
        table.add_column("Dense", justify="right")
        table.add_column("RRF", justify="right")
        table.add_column("Rerank", justify="right")
        table.add_column("Grade", justify="right")
        for item in resp.retrieved_chunks:
            sr = item.stage_ranks
            table.add_row(
                item.chunk.chunk_id,
                str(sr.bm25_rank or "-"),
                str(sr.dense_rank or "-"),
                str(sr.rrf_rank or "-"),
                f"{sr.rerank_rank or '-'} ({sr.rerank_score or item.score:.3f})",
                f"{item.relevance_grade:.2f}" if item.relevance_grade is not None else "-",
            )
        console.print(table)


@cli.command("eval")
@click.option("--kb-dir", type=click.Path(path_type=Path), default=Path("data/enterprise_kb"))
@click.option("--dataset", type=click.Path(path_type=Path), default=Path("evals/golden_dataset.jsonl"))
@click.option("--markdown", is_flag=True, help="Output benchmark table in GitHub Markdown.")
def eval_cmd(kb_dir: Path, dataset: Path, markdown: bool) -> None:
    """Run the 4-way retrieval ablation benchmark (BM25 / Dense / Hybrid / Hybrid+Rerank)."""
    container = AegisContainer(autoload_kb=False)
    container.ingest_directory(kb_dir)
    samples = load_eval_dataset(dataset)
    reports = asyncio.run(run_ablation_suite(container.orchestrator, samples))

    if markdown:
        click.echo(format_ablation_markdown(reports))
        return

    table = Table(title=f"AegisRAG Ablation Benchmark ({len(samples)} samples)")
    for col in ("Mode", "Hit@5", "Recall@5", "MRR", "nDCG@5", "Route", "CiteValid", "Faithful", "Abstain", "P95 ms"):
        table.add_column(col, justify="right" if col != "Mode" else "left")
    for r in reports:
        table.add_row(
            r.mode.value,
            f"{r.hit_at_k:.3f}",
            f"{r.recall_at_k:.3f}",
            f"{r.mrr:.3f}",
            f"{r.ndcg_at_k:.3f}",
            f"{r.route_accuracy:.3f}",
            f"{r.citation_validity:.3f}",
            f"{r.avg_faithfulness:.3f}",
            f"{r.abstention_accuracy:.3f}",
            f"{r.p95_latency_ms:.2f}",
        )
    console.print(table)


@cli.command("serve")
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=8000, type=int)
def serve_cmd(host: str, port: int) -> None:
    """Launch the FastAPI server with Uvicorn."""
    uvicorn.run("aegis_rag.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    cli()
