"""
tests/test_index_versioning.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Regression tests for the *core* promise of the project: searching a historical
LanceDB version must reproduce the index as it existed at that version, not the
live index.

Before the checkout fix, ``search(version=...)`` silently searched the latest
table (the version hint was passed via ``storage_options`` and ignored), so
these assertions would have failed. They run against a real local LanceDB.
"""

from __future__ import annotations

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline


class MockEmbedder:
    """Deterministic 4-dim embedder so retrieval is reproducible."""

    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(hash(t) % 100) / 100, 0.1, 0.2, 0.3] for t in texts]


@pytest.mark.asyncio
async def test_search_pinned_to_historical_version(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0, chunk_size=100, chunk_overlap=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    index = pipeline.index

    # Version 1: a single document.
    await pipeline.ingest("alpha.txt", "alpha document content")
    snap_v1 = await pipeline.take_snapshot(label="v1")
    v1 = snap_v1["lancedb_version"]

    # Version 2: add a second document.
    await pipeline.ingest("beta.txt", "beta document content")

    # The live index now holds both chunks...
    live = await index.search("alpha", top_k=10)
    assert len(live) == 2

    # ...but a search pinned to v1 must see only the first document.
    historical = await index.search("alpha", top_k=10, version=v1)
    assert len(historical) == 1
    assert historical[0].source == "alpha.txt"

    # The live handle must be unaffected by the historical checkout.
    assert await index.current_version() >= v1
    still_live = await index.search("alpha", top_k=10)
    assert len(still_live) == 2

    await pipeline.aclose()


@pytest.mark.asyncio
async def test_replay_reproduces_historical_retrieval(tmp_path):
    """End-to-end: replay of an old query must retrieve the old chunk set."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from rag_timetravel.replay.engine import ReplayEngine

    def mock_llm(answer):
        choice = MagicMock()
        choice.message.content = answer
        resp = MagicMock()
        resp.choices = [choice]
        resp.usage.prompt_tokens = 1
        resp.usage.completion_tokens = 1
        return resp

    config = PipelineConfig(auto_snapshot_every=0, chunk_size=100, chunk_overlap=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())

    await pipeline.ingest("alpha.txt", "alpha document content")
    await pipeline.take_snapshot(label="v1")
    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("v1 answer"))):
        original = await pipeline.query("alpha", top_k=10)
    assert len(original.chunks) == 1  # only alpha existed at query time

    # Index grows after the original query.
    await pipeline.ingest("beta.txt", "beta document content")
    await pipeline.take_snapshot(label="v2")

    engine = ReplayEngine(pipeline)
    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("replayed"))):
        replay = await engine.replay(original.query_id)

    # Replay must reconstruct the v1 retrieval set (1 chunk), not the live 2.
    assert len(replay.chunks_retrieved) == 1
    assert replay.chunks_retrieved[0].source == "alpha.txt"

    await pipeline.aclose()


@pytest.mark.asyncio
async def test_list_chunks_at_historical_version(tmp_path):
    """list_chunks(version=n) returns the row set that existed at version n."""
    config = PipelineConfig(auto_snapshot_every=0, chunk_size=100, chunk_overlap=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    index = pipeline.index

    await pipeline.ingest("alpha.txt", "alpha document content")
    snap_v1 = await pipeline.take_snapshot(label="v1")
    v1 = snap_v1["lancedb_version"]

    await pipeline.ingest("beta.txt", "beta document content")

    live = await index.list_chunks()
    assert len(live) == 2

    historical = await index.list_chunks(version=v1)
    assert len(historical) == 1
    assert historical[0].source == "alpha.txt"
    assert historical[0].vector is None

    with_vectors = await index.list_chunks(version=v1, include_vector=True)
    assert len(with_vectors[0].vector) == 4

    await pipeline.aclose()
