"""
tests/test_pipeline.py
~~~~~~~~~~~~~~~~~~~~~~~

Pipeline tests using a mock embedder and mock LLM so they run without
any GPU, API keys, or network access.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.events import EventType


class MockEmbedder:
    """Deterministic embedder that returns fixed 4-dim vectors."""

    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        # Return a unique but deterministic vector per text
        return [
            [float(hash(t) % 100) / 100, 0.1, 0.2, 0.3]
            for t in texts
        ]


def _mock_litellm_response(answer: str = "The answer is 42."):
    """Build a mock litellm response object."""
    choice = MagicMock()
    choice.message.content = answer
    response = MagicMock()
    response.choices = [choice]
    response.usage.prompt_tokens = 50
    response.usage.completion_tokens = 20
    return response


@pytest.fixture
def config():
    return PipelineConfig(
        model="mock/model",
        top_k=2,
        chunk_size=10,
        chunk_overlap=2,
        auto_snapshot_every=0,  # disable auto-snapshots in tests
    )


@pytest.mark.asyncio
async def test_pipeline_ingest_emits_event(tmp_path, config):
    from rag_timetravel.core.pipeline import RAGPipeline

    pipeline = await RAGPipeline.create(
        str(tmp_path), config, embedder=MockEmbedder()
    )
    doc_id = await pipeline.ingest("test.txt", "hello world foo bar baz")

    assert doc_id is not None
    # DocumentIngested event should be in the store
    events = await pipeline.store.get_by_type(EventType.DOCUMENT_INGESTED)
    assert len(events) == 1
    assert events[0].payload["source"] == "test.txt"
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_pipeline_query_emits_five_events(tmp_path, config):
    from rag_timetravel.core.pipeline import RAGPipeline

    pipeline = await RAGPipeline.create(
        str(tmp_path), config, embedder=MockEmbedder()
    )
    # Ingest something so retrieval has data
    await pipeline.ingest("doc.txt", "The answer to life the universe and everything is 42")

    mock_response = _mock_litellm_response()
    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_response)):
        result = await pipeline.query("What is the answer?")

    assert result.answer == "The answer is 42."
    assert result.query_id is not None

    events = await pipeline.store.get_by_query_id(result.query_id)
    event_types = [e.event_type for e in events]

    assert EventType.QUERY_RECEIVED in event_types
    assert EventType.RETRIEVAL_EXECUTED in event_types
    assert EventType.CONTEXT_ASSEMBLED in event_types
    assert EventType.GENERATION_EXECUTED in event_types
    assert EventType.QUERY_COMPLETED in event_types
    assert len(events) == 5
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_pipeline_event_trace(tmp_path, config):
    from rag_timetravel.core.pipeline import RAGPipeline

    pipeline = await RAGPipeline.create(
        str(tmp_path), config, embedder=MockEmbedder()
    )
    await pipeline.ingest("doc.txt", "some content here to retrieve")

    mock_response = _mock_litellm_response("Some answer.")
    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_response)):
        result = await pipeline.query("question?")

    trace = await pipeline.get_event_trace(result.query_id)
    assert len(trace) == 5
    assert all("event_type" in e for e in trace)
    assert all("timestamp" in e for e in trace)
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_snapshot_saved_to_store(tmp_path, config):
    from rag_timetravel.core.pipeline import RAGPipeline

    pipeline = await RAGPipeline.create(
        str(tmp_path), config, embedder=MockEmbedder()
    )
    await pipeline.ingest("a.txt", "content one two three four five")
    snap = await pipeline.take_snapshot(label="manual-test")

    assert snap["snapshot_id"] is not None
    assert snap["label"] == "manual-test"

    snaps = await pipeline.store.list_snapshots()
    assert len(snaps) == 1
    assert snaps[0]["snapshot_id"] == snap["snapshot_id"]
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_config_persisted(tmp_path, config):
    from rag_timetravel.core.pipeline import RAGPipeline

    pipeline = await RAGPipeline.create(
        str(tmp_path), config, embedder=MockEmbedder()
    )
    retrieved = await pipeline.store.get_config(config.config_id)
    assert retrieved is not None
    assert retrieved["model"] == config.model
    assert retrieved["top_k"] == config.top_k
    await pipeline.aclose()
