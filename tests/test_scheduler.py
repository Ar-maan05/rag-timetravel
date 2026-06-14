"""
tests/test_scheduler.py
~~~~~~~~~~~~~~~~~~~~~~~~

Tests for the SnapshotScheduler.

These tests use a very short interval so the scheduler fires quickly in the
test without loading any models or calling the network.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.core.scheduler import SnapshotScheduler


class _FixedEmbedder:
    dim = 16

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * self.dim for _ in texts]


@pytest_asyncio.fixture
async def pipeline(tmp_path: Path):
    config = PipelineConfig(
        model="ollama/gemma3",
        embedder_model="all-MiniLM-L6-v2",
        auto_snapshot_every=0,
    )
    p = await RAGPipeline.create(str(tmp_path), config, embedder=_FixedEmbedder())
    yield p
    await p.aclose()


@pytest.mark.asyncio
async def test_scheduler_takes_snapshot_after_interval(pipeline):
    """Scheduler fires and creates a snapshot after one interval tick."""
    await pipeline.ingest("doc.txt", "Some content about returns.")

    scheduler = SnapshotScheduler(
        pipeline,
        interval_seconds=0.05,  # 50 ms for fast tests
        label_prefix="test-scheduled",
        min_docs_since_last=1,
    )

    snaps_before = await pipeline.store.list_snapshots()
    assert len(snaps_before) == 0

    await scheduler.start()
    await asyncio.sleep(0.15)  # wait for at least one tick
    await scheduler.stop()

    snaps_after = await pipeline.store.list_snapshots()
    assert len(snaps_after) >= 1
    assert snaps_after[0]["label"].startswith("test-scheduled")


@pytest.mark.asyncio
async def test_scheduler_skips_when_no_new_docs(pipeline):
    """Scheduler does NOT snapshot when no new docs have been ingested."""
    scheduler = SnapshotScheduler(
        pipeline,
        interval_seconds=0.05,
        min_docs_since_last=1,
    )

    await scheduler.start()
    await asyncio.sleep(0.15)
    await scheduler.stop()

    snaps = await pipeline.store.list_snapshots()
    assert len(snaps) == 0


@pytest.mark.asyncio
async def test_scheduler_context_manager(pipeline):
    """SnapshotScheduler works as an async context manager."""
    await pipeline.ingest("doc.txt", "Content.")

    async with SnapshotScheduler(pipeline, interval_seconds=0.05, min_docs_since_last=1):
        await asyncio.sleep(0.15)

    snaps = await pipeline.store.list_snapshots()
    assert len(snaps) >= 1


@pytest.mark.asyncio
async def test_scheduler_is_running_flag(pipeline):
    """is_running reflects the scheduler state correctly."""
    scheduler = SnapshotScheduler(pipeline, interval_seconds=60)

    assert not scheduler.is_running

    await scheduler.start()
    assert scheduler.is_running

    await scheduler.stop()
    assert not scheduler.is_running


@pytest.mark.asyncio
async def test_scheduler_start_idempotent(pipeline):
    """Calling start() twice does not create two background tasks."""
    scheduler = SnapshotScheduler(pipeline, interval_seconds=60)
    await scheduler.start()
    task_first = scheduler._task
    await scheduler.start()  # second call is a no-op
    assert scheduler._task is task_first
    await scheduler.stop()
