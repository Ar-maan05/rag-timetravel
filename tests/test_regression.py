"""Tests for golden query regression runner."""

from __future__ import annotations

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.regression.runner import RegressionRunner
from rag_timetravel.regression.suite import GoldenSuite


class MockEmbedder:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(hash(t) % 100) / 100, 0.1, 0.2, 0.3] for t in texts]


@pytest.mark.asyncio
async def test_capture_then_run_unchanged_index_passes(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0, chunk_size=50, chunk_overlap=0, top_k=2)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())

    await pipeline.ingest("doc.txt", "alpha beta gamma delta epsilon")
    runner = RegressionRunner(pipeline)
    suite = await runner.capture(["alpha"], top_k=2)
    report = await runner.run(suite, threshold=0.8)

    assert report.exit_code == 0
    assert report.passed_count == 1
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_reingest_trips_regression_failure(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0, chunk_size=50, chunk_overlap=0, top_k=1)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())

    await pipeline.ingest("doc.txt", "alpha beta gamma delta")
    runner = RegressionRunner(pipeline)
    suite = await runner.capture(["alpha"], top_k=1)

    await pipeline.ingest("doc.txt", "completely different content about zebras")
    suite.queries[0].expected_sources = ["missing-source.txt"]
    report = await runner.run(suite, threshold=0.8)

    assert report.exit_code == 1
    assert report.failed_count == 1
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_golden_suite_json_roundtrip():
    suite = GoldenSuite(
        queries=[],
        embedder_model="test-model",
    )
    restored = GoldenSuite.from_json(suite.to_json())
    assert restored.embedder_model == "test-model"
