"""
rag_timetravel.core.scheduler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Cron-style snapshot scheduling.

The SnapshotScheduler runs a background asyncio task that wakes up at a
configurable interval and calls pipeline.take_snapshot() if enough time has
passed since the last snapshot. It complements the document-count-based
auto_snapshot_every policy in PipelineConfig with a time-based policy.

Usage
-----
    from rag_timetravel.core.scheduler import SnapshotScheduler

    scheduler = SnapshotScheduler(pipeline, interval_seconds=3600)

    # Start in the background (returns immediately)
    await scheduler.start()

    # ... do work ...

    # Stop gracefully before shutdown
    await scheduler.stop()

The scheduler can also be used as an async context manager:

    async with SnapshotScheduler(pipeline, interval_seconds=3600):
        await pipeline.query("...")

Attributes
----------
interval_seconds:
    How often to check whether a snapshot is due (in seconds). Default: 3600.
label_prefix:
    Prefix for auto-generated snapshot labels. Default: "scheduled".
min_docs_since_last:
    Minimum number of documents ingested since the last snapshot before a
    scheduled snapshot is actually taken. Set to 0 to snapshot on every
    interval tick regardless of activity. Default: 1.
"""

from __future__ import annotations

import asyncio
import logging
import time

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_timetravel.core.pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class SnapshotScheduler:
    """
    Time-based snapshot scheduler.

    Parameters
    ----------
    pipeline:
        A live RAGPipeline whose index.take_snapshot() will be called.
    interval_seconds:
        Seconds between each scheduled snapshot check.
    label_prefix:
        Human-readable prefix for snapshot labels, e.g. "scheduled".
    min_docs_since_last:
        Skip the snapshot if fewer than this many documents have been ingested
        since the last snapshot. Set to 0 to always snapshot on every tick.
    """

    def __init__(
        self,
        pipeline: RAGPipeline,
        interval_seconds: float = 3600.0,
        label_prefix: str = "scheduled",
        min_docs_since_last: int = 1,
    ) -> None:
        self._pipeline = pipeline
        self._interval = interval_seconds
        self._label_prefix = label_prefix
        self._min_docs = min_docs_since_last
        self._task: asyncio.Task | None = None
        self._running = False

    async def start(self) -> None:
        """Start the background scheduling loop."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="snapshot-scheduler")
        logger.info(
            "SnapshotScheduler started (interval=%.0fs, min_docs=%d)",
            self._interval,
            self._min_docs,
        )

    async def stop(self) -> None:
        """Stop the scheduler and wait for the current iteration to finish."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("SnapshotScheduler stopped.")

    async def __aenter__(self) -> SnapshotScheduler:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    # Internal ------------------------------------------------------------

    async def _loop(self) -> None:
        store = self._pipeline.store
        tick = 0

        while self._running:
            try:
                await asyncio.sleep(self._interval)
            except asyncio.CancelledError:
                break

            if not self._running:
                break

            try:
                await self._maybe_snapshot(store, tick)
            except Exception:
                logger.exception("SnapshotScheduler: error taking snapshot (will retry)")

            tick += 1

    async def _maybe_snapshot(self, store: object, tick: int) -> None:
        from rag_timetravel.core.events import EventType

        # Check how many docs have been ingested since the last snapshot
        snapshots = await store.list_snapshots()  # type: ignore[attr-defined]

        if snapshots and self._min_docs > 0:
            last_ts = snapshots[0]["timestamp"]  # most recent first
            # Count document.ingested events after the last snapshot
            from rag_timetravel.core.events import EventType as ET

            recent = await store.get_by_type(  # type: ignore[attr-defined]
                ET.DOCUMENT_INGESTED, since=last_ts
            )
            docs_since = len(recent)
        else:
            docs_since = await store.count_by_type(  # type: ignore[attr-defined]
                EventType.DOCUMENT_INGESTED
            )

        if docs_since < self._min_docs:
            logger.debug(
                "SnapshotScheduler tick %d: only %d doc(s) since last snapshot "
                "(min=%d), skipping.",
                tick,
                docs_since,
                self._min_docs,
            )
            return

        label = f"{self._label_prefix}-{int(time.time())}"
        snap = await self._pipeline.take_snapshot(label=label)
        logger.info(
            "SnapshotScheduler tick %d: snapshot taken (id=%s, lancedb_version=%d, label=%r)",
            tick,
            snap["snapshot_id"],
            snap["lancedb_version"],
            label,
        )
