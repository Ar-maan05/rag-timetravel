"""Tests for lineage tracing."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.lineage.tracer import LineageTracer


class MockEmbedder:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(hash(t) % 100) / 100, 0.1, 0.2, 0.3] for t in texts]


def _mock_llm(answer: str):
    choice = MagicMock()
    choice.message.content = answer
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.prompt_tokens = 1
    resp.usage.completion_tokens = 1
    return resp


@pytest.mark.asyncio
async def test_explain_attributes_dropped_chunk_to_reingest(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0, chunk_size=100, chunk_overlap=0, top_k=1)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())

    await pipeline.ingest("policy.txt", "refund window is thirty days")
    await pipeline.take_snapshot(label="v1")
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("thirty days"))):
        q1 = await pipeline.query("refund window")

    await pipeline.ingest("policy.txt", "zebra elephant rhino unrelated content")
    await pipeline.take_snapshot(label="v2")
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("animals"))):
        q2 = await pipeline.query("refund window")

    tracer = LineageTracer(pipeline)
    report = await tracer.explain(q1.query_id, q2.query_id)

    assert report.entries or report.snapshot_diff
    if report.entries:
        assert any(e.direction in ("removed", "added") for e in report.entries)

    await pipeline.aclose()


@pytest.mark.asyncio
async def test_diff_snapshots_detects_rechunked_doc(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0, chunk_size=20, chunk_overlap=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())

    await pipeline.ingest("doc.txt", "one two three four five six seven eight")
    snap1 = await pipeline.take_snapshot()
    v1 = snap1["lancedb_version"]

    await pipeline.ingest("doc.txt", "nine ten eleven twelve thirteen fourteen")
    snap2 = await pipeline.take_snapshot()
    v2 = snap2["lancedb_version"]

    tracer = LineageTracer(pipeline)
    diff = await tracer.diff_snapshots(v1, v2)
    assert diff.docs_rechunked

    await pipeline.aclose()
