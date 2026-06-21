"""Tests for event-log retention."""

from __future__ import annotations

import time

import pytest

from rag_timetravel.core.event_store import EventStore
from rag_timetravel.core.events import Event, EventType, query_received
from rag_timetravel.core.retention import RetentionPolicy, apply_retention


@pytest.mark.asyncio
async def test_prune_old_events_keeps_recent(store):
    old = Event(
        event_type=EventType.QUERY_RECEIVED,
        query_id="old-q",
        timestamp=time.time() - 100000,
        payload={"text": "old", "pipeline_config_id": "x"},
    )
    new = query_received("new-q", "new", "cfg")
    await store.append(old)
    await store.append(new)

    deleted = await store.prune_events(before=time.time() - 50000, keep_query_ids={"new-q"})
    assert deleted >= 1
    remaining = await store.get_by_query_id("new-q")
    assert len(remaining) == 1


@pytest.mark.asyncio
async def test_prune_snapshots_keeps_newest(store):
    now = time.time()
    for i in range(5):
        await store.save_snapshot(
            snapshot_id=f"snap-{i}",
            lancedb_version=i + 1,
            doc_count=1,
            vector_count=1,
            timestamp=now + i,
            pipeline_config_id="cfg",
            label=f"v{i}",
        )

    pruned = await store.prune_snapshots(keep_last=2)
    assert len(pruned) == 3
    snaps = await store.list_snapshots()
    assert len(snaps) == 2


@pytest.mark.asyncio
async def test_apply_retention_drops_replay_events(store):
    replay = Event(
        event_type=EventType.REPLAY_STARTED,
        query_id="r1",
        payload={"text": "x"},
    )
    await store.append(replay)
    policy = RetentionPolicy(compact_replay_events=True, max_snapshots=0)
    result = await apply_retention(store, policy)
    assert result.replay_events_deleted >= 1
    assert await store.count_by_type(EventType.REPLAY_STARTED) == 0


@pytest.mark.asyncio
async def test_apply_retention_dry_run(store):
    await store.append(query_received("q1", "hello", "cfg"))
    policy = RetentionPolicy(
        compact_replay_events=True,
        max_event_age_seconds=1,
        max_snapshots=0,
    )
    result = await apply_retention(store, policy, dry_run=True)
    assert result.replay_events_deleted == 0
    assert await store.count() >= 1
