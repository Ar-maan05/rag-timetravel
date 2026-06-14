"""
tests/test_event_store.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for EventStore, the append-only SQLite event log.

These tests use the in-memory store fixture from conftest.py and run in
< 100ms total. No LanceDB, no embedder, no LLM calls.
"""

from __future__ import annotations

import time

import pytest

from rag_timetravel.core.event_store import EventStore
from rag_timetravel.core.events import (
    Event,
    EventType,
    document_ingested,
    generation_executed,
    index_snapshot_taken,
    query_completed,
    query_received,
    retrieval_executed,
)

# ── Append + read ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_append_and_retrieve(store: EventStore):
    event = query_received("qid-1", "What is RAG?", "cfg-1")
    await store.append(event)

    events = await store.get_by_query_id("qid-1")
    assert len(events) == 1
    assert events[0].event_type == EventType.QUERY_RECEIVED
    assert events[0].payload["text"] == "What is RAG?"
    assert events[0].query_id == "qid-1"


@pytest.mark.asyncio
async def test_append_many(store: EventStore):
    events = [
        query_received("qid-2", "Hello", "cfg-1"),
        retrieval_executed("qid-2", "snap-1", ["c1", "c2"], [0.9, 0.8], 12.5),
        query_completed("qid-2", 250.0),
    ]
    await store.append_many(events)

    retrieved = await store.get_by_query_id("qid-2")
    assert len(retrieved) == 3
    types = [e.event_type for e in retrieved]
    assert EventType.QUERY_RECEIVED in types
    assert EventType.RETRIEVAL_EXECUTED in types
    assert EventType.QUERY_COMPLETED in types


@pytest.mark.asyncio
async def test_get_by_type(store: EventStore):
    await store.append(query_received("qid-3", "A", "cfg-1"))
    await store.append(document_ingested("doc-1", "file.txt", 5))
    await store.append(query_received("qid-4", "B", "cfg-1"))

    query_events = await store.get_by_type(EventType.QUERY_RECEIVED)
    assert len(query_events) == 2

    doc_events = await store.get_by_type(EventType.DOCUMENT_INGESTED)
    assert len(doc_events) == 1


@pytest.mark.asyncio
async def test_get_by_type_time_range(store: EventStore):
    t0 = time.time()

    await store.append(
        Event(
            event_type=EventType.QUERY_RECEIVED,
            query_id="old",
            payload={"text": "old", "pipeline_config_id": "cfg"},
            timestamp=t0 - 100,
        )
    )
    await store.append(
        Event(
            event_type=EventType.QUERY_RECEIVED,
            query_id="new",
            payload={"text": "new", "pipeline_config_id": "cfg"},
            timestamp=t0,
        )
    )

    # Only events since t0 - 50
    recent = await store.get_by_type(EventType.QUERY_RECEIVED, since=t0 - 50)
    assert len(recent) == 1
    assert recent[0].query_id == "new"


@pytest.mark.asyncio
async def test_duplicate_event_id_raises(store: EventStore):
    e = query_received("qid-5", "Test", "cfg-1")
    await store.append(e)
    with pytest.raises(Exception):
        await store.append(e)  # same event_id


@pytest.mark.asyncio
async def test_count(store: EventStore):
    assert await store.count() == 0
    await store.append(query_received("qid-6", "test", "cfg-1"))
    assert await store.count() == 1
    await store.append(query_received("qid-7", "test2", "cfg-1"))
    assert await store.count() == 2


# ── Snapshots ──────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_save_and_retrieve_snapshot(store: EventStore):
    now = time.time()
    await store.save_snapshot(
        snapshot_id="snap-1",
        lancedb_version=3,
        doc_count=10,
        vector_count=50,
        timestamp=now,
        pipeline_config_id="cfg-1",
        label="test-snapshot",
    )

    snap = await store.get_snapshot("snap-1")
    assert snap is not None
    assert snap["lancedb_version"] == 3
    assert snap["label"] == "test-snapshot"


@pytest.mark.asyncio
async def test_get_snapshot_before(store: EventStore):
    t = time.time()
    await store.save_snapshot("s1", 1, 5, 25, t - 100, "cfg-1")
    await store.save_snapshot("s2", 2, 8, 40, t - 50, "cfg-1")
    await store.save_snapshot("s3", 3, 10, 50, t, "cfg-1")

    # Should return s2, not s3
    snap = await store.get_snapshot_before(t - 10)
    assert snap["snapshot_id"] == "s2"
    assert snap["lancedb_version"] == 2


@pytest.mark.asyncio
async def test_get_snapshot_before_none(store: EventStore):
    result = await store.get_snapshot_before(time.time())
    assert result is None


@pytest.mark.asyncio
async def test_list_snapshots_ordered(store: EventStore):
    t = time.time()
    await store.save_snapshot("s1", 1, 0, 0, t - 200, "cfg-1")
    await store.save_snapshot("s2", 2, 0, 0, t - 100, "cfg-1")

    snaps = await store.list_snapshots()
    # list_snapshots returns newest first
    assert snaps[0]["snapshot_id"] == "s2"
    assert snaps[1]["snapshot_id"] == "s1"


# ── Configs ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_save_and_get_config(store: EventStore):
    from rag_timetravel.core.config import PipelineConfig

    cfg = PipelineConfig(model="ollama/gemma3", top_k=6)
    await store.save_config(cfg.config_id, time.time(), cfg.to_json())

    retrieved = await store.get_config(cfg.config_id)
    assert retrieved is not None
    assert retrieved["model"] == "ollama/gemma3"
    assert retrieved["top_k"] == 6


@pytest.mark.asyncio
async def test_get_config_missing(store: EventStore):
    result = await store.get_config("nonexistent-id")
    assert result is None


# ── Event round-trip ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_event_round_trip_all_types(store: EventStore):
    """Verify every event constructor survives a store round-trip."""
    events = [
        query_received("q1", "test", "cfg"),
        retrieval_executed("q1", "snap-1", ["c1"], [0.95], 10.0),
        generation_executed("q1", "ollama/gemma3", 100, 50, "The answer.", 200.0),
        query_completed("q1", 300.0),
        document_ingested("doc-1", "test.txt", 3),
        index_snapshot_taken("snap-1", 1, 5, 15, "cfg"),
    ]
    await store.append_many(events)

    all_events = await store.get_range(limit=100)
    assert len(all_events) == len(events)

    stored_types = {e.event_type for e in all_events}
    expected_types = {e.event_type for e in events}
    assert stored_types == expected_types
