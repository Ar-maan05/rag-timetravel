"""
tests/test_replay.py + test_diff.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Tests for the ReplayEngine and Comparator.
All LLM calls are mocked.
"""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.events import EventType


class MockEmbedder:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(hash(t) % 100) / 100, 0.1, 0.2, 0.3] for t in texts]


def mock_llm(answer: str = "Mock answer."):
    choice = MagicMock()
    choice.message.content = answer
    response = MagicMock()
    response.choices = [choice]
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 5
    return response


# ── ReplayEngine ───────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_replay_unknown_query_raises(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.replay.engine import ReplayEngine

    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    engine = ReplayEngine(pipeline)

    with pytest.raises(ValueError, match="No events found"):
        await engine.replay("nonexistent-id")
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_replay_produces_replay_events(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.replay.engine import ReplayEngine

    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    await pipeline.ingest("doc.txt", "content to retrieve and replay")

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("Original."))):
        original = await pipeline.query("What?")

    # Take a snapshot so replay has a version anchor
    await pipeline.take_snapshot(label="before-replay")

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("Replayed."))):
        engine = ReplayEngine(pipeline)
        result = await engine.replay(original.query_id)

    assert result.original_query_id == original.query_id
    assert result.answer == "Replayed."
    assert result.replay_id != original.query_id

    # Replay events should be in the store under the replay_id
    events = await pipeline.store.get_by_query_id(result.replay_id)
    event_types = [e.event_type for e in events]
    assert EventType.REPLAY_STARTED in event_types
    assert EventType.REPLAY_RETRIEVAL_EXECUTED in event_types
    assert EventType.REPLAY_GENERATION_EXECUTED in event_types
    assert EventType.REPLAY_COMPLETED in event_types
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_replay_as_of(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.replay.engine import ReplayEngine

    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    await pipeline.ingest("doc.txt", "replay as-of content")

    t_now = time.time()
    await pipeline.store.save_snapshot(
        snapshot_id="snap-asof",
        lancedb_version=1,
        doc_count=1,
        vector_count=3,
        timestamp=t_now - 60,
        pipeline_config_id=config.config_id,
        label="sixty-seconds-ago",
    )

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("As-of answer."))):
        engine = ReplayEngine(pipeline)
        result = await engine.replay_as_of("What?", as_of=t_now - 30)

    assert result.answer == "As-of answer."
    assert result.original_query_id is None  # as-of replay has no original
    await pipeline.aclose()


# ── Comparator / DiffReport ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_diff_identical_queries(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.diff.comparator import Comparator

    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    await pipeline.ingest("doc.txt", "common content for both queries")

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("Same answer."))):
        r1 = await pipeline.query("Same question?")
        r2 = await pipeline.query("Same question?")

    cmp = Comparator(pipeline)
    report = await cmp.compare(r1.query_id, r2.query_id)

    # Both queries hit the same index → same chunks → no adds/removes
    assert report.left_query_id == r1.query_id
    assert report.right_query_id == r2.query_id
    assert len(report.chunks_added) == 0
    assert len(report.chunks_removed) == 0
    # Identical answers → high similarity
    assert report.token_overlap > 0.8
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_diff_to_dict_keys(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.diff.comparator import Comparator

    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    await pipeline.ingest("a.txt", "first document content here")

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("Answer A."))):
        r1 = await pipeline.query("Q?")
    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("Answer B."))):
        r2 = await pipeline.query("Q?")

    cmp = Comparator(pipeline)
    report = await cmp.compare(r1.query_id, r2.query_id)
    d = report.to_dict()

    required_keys = {
        "query_text",
        "left_query_id",
        "right_query_id",
        "left_answer",
        "right_answer",
        "chunks_added",
        "chunks_removed",
        "chunk_deltas",
        "answer_similarity",
        "token_overlap",
        "left_latency_ms",
        "right_latency_ms",
        "latency_delta_ms",
    }
    assert required_keys.issubset(d.keys())
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_diff_to_text_format(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.diff.comparator import Comparator

    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    await pipeline.ingest("a.txt", "text for diff test here and now")

    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("Left answer."))):
        r1 = await pipeline.query("Q?")
    with patch("litellm.acompletion", new=AsyncMock(return_value=mock_llm("Right answer."))):
        r2 = await pipeline.query("Q?")

    cmp = Comparator(pipeline)
    report = await cmp.compare(r1.query_id, r2.query_id)
    text = report.to_text()

    assert "Left answer." in text
    assert "Right answer." in text
    assert "Retrieval changed" in text
    await pipeline.aclose()
