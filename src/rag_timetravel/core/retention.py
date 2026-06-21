"""Event-log retention and compaction."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rag_timetravel.core.events import EventType

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


@dataclass
class RetentionPolicy:
    """Policy for pruning old events and snapshot metadata."""

    max_snapshots: int = 50
    max_event_age_seconds: float | None = None
    compact_replay_events: bool = True
    keep_referenced_query_ids: bool = True


@dataclass
class RetentionResult:
    """Counts from a retention run."""

    replay_events_deleted: int = 0
    aged_events_deleted: int = 0
    snapshots_pruned: int = 0
    pruned_lancedb_versions: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "replay_events_deleted": self.replay_events_deleted,
            "aged_events_deleted": self.aged_events_deleted,
            "snapshots_pruned": self.snapshots_pruned,
            "pruned_lancedb_versions": self.pruned_lancedb_versions or [],
        }


async def apply_retention(
    store: Any,
    policy: RetentionPolicy,
    dry_run: bool = False,
) -> RetentionResult:
    """
    Apply retention policy in order: replay events, aged events, snapshot trim.

    Pruning snapshot metadata only removes time-travel pointers. Underlying
    LanceDB dataset versions are not deleted.
    """
    result = RetentionResult()

    if policy.compact_replay_events:
        replay_types = [
            EventType.REPLAY_STARTED.value,
            EventType.REPLAY_RETRIEVAL_EXECUTED.value,
            EventType.REPLAY_GENERATION_EXECUTED.value,
            EventType.REPLAY_COMPLETED.value,
        ]
        if not dry_run:
            result.replay_events_deleted = await store.delete_events_by_types(replay_types)
        else:
            result.replay_events_deleted = await store.count_events_by_types(replay_types)

    if policy.max_event_age_seconds is not None:
        import time

        cutoff = time.time() - policy.max_event_age_seconds
        keep_ids: set[str] | None = None
        if policy.keep_referenced_query_ids:
            keep_ids = await store.list_query_ids()
        if not dry_run:
            result.aged_events_deleted = await store.prune_events(
                before=cutoff,
                keep_query_ids=keep_ids,
            )
        else:
            result.aged_events_deleted = await store.count_events_before(
                cutoff,
                keep_query_ids=keep_ids,
            )

    if policy.max_snapshots > 0:
        if not dry_run:
            pruned = await store.prune_snapshots(keep_last=policy.max_snapshots)
            result.snapshots_pruned = len(pruned)
            result.pruned_lancedb_versions = pruned
        else:
            excess = await store.count_snapshots_beyond(policy.max_snapshots)
            result.snapshots_pruned = excess

    if not dry_run:
        vacuum = getattr(store, "vacuum", None)
        if vacuum is not None:
            await vacuum()

    return result


class RetentionScheduler:
    """Periodic retention scheduler (mirrors SnapshotScheduler structure)."""

    def __init__(
        self,
        store: Any,
        policy: RetentionPolicy,
        interval_seconds: float = 86400.0,
    ) -> None:
        self._store = store
        self._policy = policy
        self._interval = interval_seconds
        self._task: asyncio.Task | None = None
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="retention-scheduler")
        logger.info("RetentionScheduler started (interval=%.0fs)", self._interval)

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("RetentionScheduler stopped.")

    async def __aenter__(self) -> RetentionScheduler:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    @property
    def is_running(self) -> bool:
        return self._running and self._task is not None and not self._task.done()

    async def _loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self._interval)
            except asyncio.CancelledError:
                break
            if not self._running:
                break
            try:
                await apply_retention(self._store, self._policy)
            except Exception:
                logger.exception("RetentionScheduler: error during retention (will retry)")
