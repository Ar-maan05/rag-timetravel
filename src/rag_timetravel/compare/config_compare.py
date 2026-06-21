"""Cross-config comparison for RAG pipeline settings."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from rag_timetravel.cli.ingest_utils import collect_text_files
from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.diff.comparator import Comparator, DiffReport

if TYPE_CHECKING:
    pass


@dataclass
class ConfigCompareReport:
    """Comparison of two configs over the same corpus and queries."""

    config_a_id: str
    config_b_id: str
    per_query: list[DiffReport] = field(default_factory=list)
    mean_retrieval_overlap: float = 0.0
    mean_answer_similarity: float = 0.0
    mean_latency_delta_ms: float = 0.0
    note: str = (
        "Answer embedding similarity uses config_a's embedder (asymmetric by design)."
    )

    def to_dict(self) -> dict:
        return {
            "config_a_id": self.config_a_id,
            "config_b_id": self.config_b_id,
            "mean_retrieval_overlap": self.mean_retrieval_overlap,
            "mean_answer_similarity": self.mean_answer_similarity,
            "mean_latency_delta_ms": self.mean_latency_delta_ms,
            "note": self.note,
            "per_query": [d.to_dict() for d in self.per_query],
        }

    def to_text(self) -> str:
        lines = [
            f"Config compare: {self.config_a_id[:8]}... vs {self.config_b_id[:8]}...",
            f"  Mean retrieval overlap:  {self.mean_retrieval_overlap:.3f}",
            f"  Mean answer similarity:  {self.mean_answer_similarity:.3f}",
            f"  Mean latency delta (ms): {self.mean_latency_delta_ms:+.1f}",
            f"  Note: {self.note}",
            "",
        ]
        for d in self.per_query:
            lines.append(f"Query: {d.query_text!r}")
            lines.append(
                f"  chunks added={len(d.chunks_added)} removed={len(d.chunks_removed)} "
                f"answer_sim={d.answer_similarity:.3f}"
            )
        return "\n".join(lines)


async def compare_configs(
    corpus_path: str | Path,
    config_a: PipelineConfig,
    config_b: PipelineConfig,
    queries: list[str],
    base_tmp: str | None = None,
    embedder_a=None,
    embedder_b=None,
) -> ConfigCompareReport:
    """
    Build two ephemeral indexes, ingest the same corpus, and diff each query.

    Parameters
    ----------
    corpus_path:
        Directory or file of .txt/.md documents.
    config_a, config_b:
        Pipeline configurations to compare.
    queries:
        Query texts to run on both pipelines.
    base_tmp:
        Optional base directory for temp project dirs.
    embedder_a, embedder_b:
        Optional embedder overrides (useful in tests).
    """
    files = collect_text_files(corpus_path, recursive=True)
    if not files:
        raise ValueError(f"No .txt or .md files found under {corpus_path!r}")

    ctx = tempfile.TemporaryDirectory(dir=base_tmp)
    tmp_root = Path(ctx.name)
    path_a = tmp_root / "config_a"
    path_b = tmp_root / "config_b"

    pipeline_a = await RAGPipeline.create(str(path_a), config_a, embedder=embedder_a)
    pipeline_b = await RAGPipeline.create(str(path_b), config_b, embedder=embedder_b)

    try:
        for f in files:
            text = f.read_text(encoding="utf-8", errors="ignore")
            await pipeline_a.ingest(source=str(f), text=text)
            await pipeline_b.ingest(source=str(f), text=text)

        cmp_a = Comparator(pipeline_a)
        per_query: list[DiffReport] = []
        overlaps: list[float] = []
        answer_sims: list[float] = []
        latency_deltas: list[float] = []

        for q in queries:
            result_a = await pipeline_a.query(q)
            result_b = await pipeline_b.query(q)

            left_scores = {c.chunk_id: c.score for c in result_a.chunks}
            right_scores = {c.chunk_id: c.score for c in result_b.chunks}
            left_sources = {c.source for c in result_a.chunks}
            right_sources = {c.source for c in result_b.chunks}
            source_union = left_sources | right_sources
            overlap = (
                len(left_sources & right_sources) / len(source_union) if source_union else 1.0
            )
            overlaps.append(overlap)

            report = await cmp_a._diff(
                query_text=q,
                left_query_id=result_a.query_id,
                right_query_id=result_b.query_id,
                left_answer=result_a.answer,
                right_answer=result_b.answer,
                left_chunks=left_scores,
                right_chunks=right_scores,
                left_latency_ms=result_a.total_latency_ms,
                right_latency_ms=result_b.total_latency_ms,
            )
            per_query.append(report)
            answer_sims.append(report.answer_similarity)
            latency_deltas.append(report.latency_delta_ms)

        mean_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0
        mean_sim = sum(answer_sims) / len(answer_sims) if answer_sims else 0.0
        mean_lat = sum(latency_deltas) / len(latency_deltas) if latency_deltas else 0.0

        return ConfigCompareReport(
            config_a_id=config_a.config_id,
            config_b_id=config_b.config_id,
            per_query=per_query,
            mean_retrieval_overlap=mean_overlap,
            mean_answer_similarity=mean_sim,
            mean_latency_delta_ms=mean_lat,
        )
    finally:
        await pipeline_a.aclose()
        await pipeline_b.aclose()
        ctx.cleanup()
