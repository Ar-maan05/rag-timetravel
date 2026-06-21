"""Tests for embedding drift detection."""

from __future__ import annotations

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.drift.detector import EmbeddingDriftDetector
from rag_timetravel.index.manager import ChunkRow


class MockEmbedderV1:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class MockEmbedderV2:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0, 1.0, 0.0, 0.0] for _ in texts]


@pytest.mark.asyncio
async def test_unchanged_source_low_drift(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0, chunk_size=100, chunk_overlap=0)
    embedder = MockEmbedderV1()
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=embedder)

    await pipeline.ingest("stable.txt", "same content always")
    snap1 = await pipeline.take_snapshot()
    v1 = snap1["lancedb_version"]

    await pipeline.ingest("other.txt", "unrelated document")
    snap2 = await pipeline.take_snapshot()
    v2 = snap2["lancedb_version"]

    detector = EmbeddingDriftDetector(pipeline)
    sd = await detector.drift_for_source("stable.txt", v1, v2, snap1, snap2)
    assert sd.centroid_cosine is not None
    assert sd.centroid_cosine > 0.99

    await pipeline.aclose()


@pytest.mark.asyncio
async def test_embedder_swap_high_drift(tmp_path):
    import time

    config = PipelineConfig(auto_snapshot_every=0, chunk_size=100, chunk_overlap=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedderV1())

    await pipeline.ingest("doc.txt", "hello world")
    snap1 = await pipeline.take_snapshot()
    v1 = snap1["lancedb_version"]

    pipeline._index._embedder = MockEmbedderV2()
    new_cfg = config.bump()
    new_cfg.embedder_model = "v2-model"
    await pipeline.update_config(new_cfg)

    await pipeline.ingest("doc.txt", "hello world updated")
    snap2 = await pipeline.take_snapshot()
    v2 = snap2["lancedb_version"]

    store = pipeline.store
    snap1_row = await store.get_snapshot(snap1["snapshot_id"])
    snap2_row = await store.get_snapshot(snap2["snapshot_id"])

    detector = EmbeddingDriftDetector(pipeline)
    sd = await detector.drift_for_source("doc.txt", v1, v2, snap1_row, snap2_row)
    assert sd.centroid_cosine is not None
    assert sd.centroid_cosine < 1.0
    assert "embedder changed" in sd.embedder_note

    await pipeline.aclose()


@pytest.mark.asyncio
async def test_dimension_change_incomparable(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedderV1())
    await pipeline.ingest("doc.txt", "content")
    snap1 = await pipeline.take_snapshot()
    await pipeline.ingest("other.txt", "more content")
    snap2 = await pipeline.take_snapshot()
    v1 = snap1["lancedb_version"]
    v2 = snap2["lancedb_version"]

    detector = EmbeddingDriftDetector(pipeline)

    async def fake_list(version, include_vector=False):
        if version == v1:
            return [
                ChunkRow("c1", "d1", "doc.txt", "a", vector=[1.0, 0.0, 0.0, 0.0]),
            ]
        return [
            ChunkRow(
                "c2",
                "d2",
                "doc.txt",
                "b",
                vector=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
        ]

    pipeline._index.list_chunks = fake_list
    sd = await detector.drift_for_source("doc.txt", v1, v2, snap1, snap2)
    assert sd.incomparable
    assert "dimension changed" in sd.incomparable_reason

    await pipeline.aclose()
