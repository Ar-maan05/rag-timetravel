"""Detect embedding drift for sources across index versions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rag_timetravel.diff.metrics import cosine

if TYPE_CHECKING:
    from rag_timetravel.core.pipeline import RAGPipeline


@dataclass
class SourceDrift:
    """Drift metrics for one source document."""

    source: str
    centroid_cosine: float | None = None
    mean_chunk_cosine: float | None = None
    chunk_count_a: int = 0
    chunk_count_b: int = 0
    incomparable: bool = False
    incomparable_reason: str = ""
    embedder_note: str = ""

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "centroid_cosine": self.centroid_cosine,
            "mean_chunk_cosine": self.mean_chunk_cosine,
            "chunk_count_a": self.chunk_count_a,
            "chunk_count_b": self.chunk_count_b,
            "incomparable": self.incomparable,
            "incomparable_reason": self.incomparable_reason,
            "embedder_note": self.embedder_note,
        }


@dataclass
class DriftScanReport:
    """Result of scanning all sources for drift."""

    version_a: int
    version_b: int
    threshold: float
    sources: list[SourceDrift] = field(default_factory=list)
    embedder_changed: bool = False
    embedder_note: str = ""

    def to_dict(self) -> dict:
        return {
            "version_a": self.version_a,
            "version_b": self.version_b,
            "threshold": self.threshold,
            "embedder_changed": self.embedder_changed,
            "embedder_note": self.embedder_note,
            "sources": [s.to_dict() for s in self.sources],
        }


class EmbeddingDriftDetector:
    """Track embedding drift for sources across snapshots."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._pipeline = pipeline
        self._index = pipeline.index
        self._store = pipeline.store

    async def drift_for_source(
        self,
        source: str,
        version_a: int,
        version_b: int,
        snapshot_a: dict | None = None,
        snapshot_b: dict | None = None,
    ) -> SourceDrift:
        """Compare embeddings for one source between two versions."""
        rows_a = [
            r
            for r in await self._index.list_chunks(version_a, include_vector=True)
            if r.source == source
        ]
        rows_b = [
            r
            for r in await self._index.list_chunks(version_b, include_vector=True)
            if r.source == source
        ]

        embedder_note = await self._embedder_note(snapshot_a, snapshot_b)

        if not rows_a or not rows_b:
            return SourceDrift(
                source=source,
                chunk_count_a=len(rows_a),
                chunk_count_b=len(rows_b),
                embedder_note=embedder_note,
            )

        vecs_a = [r.vector for r in rows_a if r.vector]
        vecs_b = [r.vector for r in rows_b if r.vector]
        if not vecs_a or not vecs_b:
            return SourceDrift(
                source=source,
                chunk_count_a=len(rows_a),
                chunk_count_b=len(rows_b),
                embedder_note=embedder_note,
            )

        if len(vecs_a[0]) != len(vecs_b[0]):
            return SourceDrift(
                source=source,
                chunk_count_a=len(rows_a),
                chunk_count_b=len(rows_b),
                incomparable=True,
                incomparable_reason="incomparable (dimension changed)",
                embedder_note=embedder_note,
            )

        centroid_a = _mean_vector(vecs_a)
        centroid_b = _mean_vector(vecs_b)
        centroid_sim = cosine(centroid_a, centroid_b)

        mean_chunk: float | None = None
        if len(rows_a) == len(rows_b):
            pairs = zip(
                sorted(rows_a, key=lambda r: r.text),
                sorted(rows_b, key=lambda r: r.text),
            )
            sims: list[float] = []
            for ra, rb in pairs:
                if ra.vector and rb.vector:
                    sims.append(cosine(ra.vector, rb.vector))
            if sims:
                mean_chunk = sum(sims) / len(sims)

        return SourceDrift(
            source=source,
            centroid_cosine=centroid_sim,
            mean_chunk_cosine=mean_chunk,
            chunk_count_a=len(rows_a),
            chunk_count_b=len(rows_b),
            embedder_note=embedder_note,
        )

    async def scan(
        self,
        version_a: int,
        version_b: int,
        threshold: float = 0.9,
        snapshot_a: dict | None = None,
        snapshot_b: dict | None = None,
    ) -> DriftScanReport:
        """Find sources whose centroid cosine falls below threshold."""
        rows_a = await self._index.list_chunks(version_a)
        rows_b = await self._index.list_chunks(version_b)
        sources_a = {r.source for r in rows_a}
        sources_b = {r.source for r in rows_b}
        common = sorted(sources_a & sources_b)

        embedder_note = await self._embedder_note(snapshot_a, snapshot_b)
        embedder_changed = bool(embedder_note)

        drifted: list[SourceDrift] = []
        for source in common:
            sd = await self.drift_for_source(
                source, version_a, version_b, snapshot_a, snapshot_b
            )
            if sd.incomparable:
                drifted.append(sd)
            elif sd.centroid_cosine is not None and sd.centroid_cosine < threshold:
                drifted.append(sd)

        drifted.sort(key=lambda s: s.centroid_cosine if s.centroid_cosine is not None else -1.0)
        return DriftScanReport(
            version_a=version_a,
            version_b=version_b,
            threshold=threshold,
            sources=drifted,
            embedder_changed=embedder_changed,
            embedder_note=embedder_note,
        )

    async def _embedder_note(
        self,
        snapshot_a: dict | None,
        snapshot_b: dict | None,
    ) -> str:
        if not snapshot_a or not snapshot_b:
            return ""
        cfg_a = await self._store.get_config(snapshot_a["pipeline_config_id"])
        cfg_b = await self._store.get_config(snapshot_b["pipeline_config_id"])
        if not cfg_a or not cfg_b:
            return ""
        model_a = cfg_a.get("embedder_model", "")
        model_b = cfg_b.get("embedder_model", "")
        if model_a != model_b:
            return f"embedder changed: {model_a} -> {model_b}"
        return ""


def _mean_vector(vectors: list[list[float]]) -> list[float]:
    dim = len(vectors[0])
    sums = [0.0] * dim
    for vec in vectors:
        for i, v in enumerate(vec):
            sums[i] += v
    n = float(len(vectors))
    return [s / n for s in sums]
