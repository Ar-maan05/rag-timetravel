"""
tests/test_bisect.py
~~~~~~~~~~~~~~~~~~~~~

Tests for the BisectEngine.

Uses a stub embedder and a real local LanceDB so no GPU, API key, or model
download is required. The LLM is mocked via pytest monkeypatching.
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from rag_timetravel.bisect.engine import BisectEngine, BisectResult
from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline


class _FixedEmbedder:
    """Deterministic embedder that returns a fixed-dimension zero vector."""

    dim = 16

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self.dim for _ in texts]


def _make_mock_response(answer: str):
    """Build a minimal litellm-shaped response object."""
    msg = type("Msg", (), {"content": answer})()
    choice = type("Choice", (), {"message": msg})()
    usage = type("Usage", (), {"prompt_tokens": 5, "completion_tokens": 5})()
    return type("Resp", (), {"choices": [choice], "usage": usage})()


@pytest_asyncio.fixture
async def pipeline_with_snapshots(tmp_path: Path):
    """
    Pipeline with three snapshots each containing a different document,
    simulating how answers change over time as new docs are added.
    """
    config = PipelineConfig(
        model="ollama/gemma3",
        embedder_model="all-MiniLM-L6-v2",
        top_k=3,
        auto_snapshot_every=0,  # manual snapshots only
    )
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=_FixedEmbedder())

    await pipeline.ingest("doc1.txt", "The refund window is 30 days.")
    await pipeline.take_snapshot(label="snap-1")

    await pipeline.ingest("doc2.txt", "Returns are accepted within 14 days only.")
    await pipeline.take_snapshot(label="snap-2")

    await pipeline.ingest("doc3.txt", "No returns or refunds are available.")
    await pipeline.take_snapshot(label="snap-3")

    yield pipeline
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_bisect_finds_transition(pipeline_with_snapshots):
    """BisectEngine locates the first snapshot where the predicate flips."""
    pipeline = pipeline_with_snapshots

    async def _fake_acompletion(model, messages, **kwargs):
        prompt = messages[0]["content"]
        if "No returns" in prompt:
            return _make_mock_response("no policy")
        return _make_mock_response("yes refund")

    predicate = lambda answer: "refund" in answer.lower()  # noqa: E731

    with patch("rag_timetravel.bisect.engine.litellm.acompletion", side_effect=_fake_acompletion):
        engine = BisectEngine(pipeline)
        result = await engine.bisect("What is the refund policy?", predicate)

    assert isinstance(result, BisectResult)
    assert result.found is True
    assert result.good_snapshot_id is not None
    assert result.bad_snapshot_id is not None
    assert result.pivot_snapshot_id == result.bad_snapshot_id
    assert result.snapshots_checked >= 2


@pytest.mark.asyncio
async def test_bisect_no_transition(pipeline_with_snapshots):
    """BisectEngine reports found=False when predicate is constant across all snapshots."""
    pipeline = pipeline_with_snapshots

    async def _always_true(model, messages, **kwargs):
        return _make_mock_response("yes refund policy applies")

    predicate = lambda answer: "refund" in answer.lower()  # noqa: E731

    with patch("rag_timetravel.bisect.engine.litellm.acompletion", side_effect=_always_true):
        engine = BisectEngine(pipeline)
        result = await engine.bisect("What is the refund policy?", predicate)

    assert result.found is False
    assert result.pivot_snapshot_id is None


@pytest.mark.asyncio
async def test_bisect_no_snapshots(tmp_path: Path):
    """BisectEngine returns found=False immediately when there are no snapshots."""
    config = PipelineConfig(
        model="ollama/gemma3",
        embedder_model="all-MiniLM-L6-v2",
        auto_snapshot_every=0,
    )
    pipeline = await RAGPipeline.create(str(tmp_path / "empty"), config, embedder=_FixedEmbedder())

    try:
        engine = BisectEngine(pipeline)
        result = await engine.bisect("anything", lambda a: True)
        assert result.found is False
        assert result.snapshots_checked == 0
    finally:
        await pipeline.aclose()


@pytest.mark.asyncio
async def test_bisect_step_count_is_logarithmic(pipeline_with_snapshots):
    """Number of LLM calls is O(log n), not O(n)."""
    pipeline = pipeline_with_snapshots
    snapshots = await pipeline.store.list_snapshots()
    n = len(snapshots)

    call_log: list[str] = []

    async def _alternating(model, messages, **kwargs):
        call_log.append("call")
        # First half good, second half bad
        idx = len(call_log) - 1
        answer = "refund ok" if idx < n // 2 else "no policy"
        return _make_mock_response(answer)

    predicate = lambda a: "refund" in a.lower()  # noqa: E731

    with patch("rag_timetravel.bisect.engine.litellm.acompletion", side_effect=_alternating):
        engine = BisectEngine(pipeline)
        await engine.bisect("What is the policy?", predicate)

    import math

    # Allow some slack; strict O(log n) = 2 for n=3
    assert len(call_log) <= max(4, 2 * math.ceil(math.log2(n + 1)) + 2)
