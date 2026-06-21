"""
tests/test_event_store_pg.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for PostgresEventStore.

These tests run against a real PostgreSQL instance specified by the
RAG_TEST_POSTGRES_URL environment variable.
"""

from __future__ import annotations

import os
import time

import pytest
import pytest_asyncio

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


@pytest_asyncio.fixture
async def pg_store():
    dsn = os.getenv("RAG_TEST_POSTGRES_URL")
    if not dsn:
        pytest.skip("RAG_TEST_POSTGRES_URL not set")

    try:
        import asyncpg

        from rag_timetravel.core.event_store_pg import PostgresEventStore
    except ImportError:
        pytest.skip("asyncpg not installed")
        return

    # Connect and clean up existing tables to ensure isolation
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute("DROP TABLE IF EXISTS events, snapshots, pipeline_configs CASCADE;")
    finally:
        await conn.close()

    s = await PostgresEventStore.create(dsn)
    yield s

    # Clean up after test
    try:
        async with s._pool.acquire() as conn:
            await conn.execute("DROP TABLE IF EXISTS events, snapshots, pipeline_configs CASCADE;")
    except Exception:
        pass
    await s.close()


@pytest.mark.asyncio
async def test_pg_append_and_retrieve(pg_store):
    event = query_received("qid-1", "What is RAG?", "cfg-1")
    await pg_store.append(event)

    events = await pg_store.get_by_query_id("qid-1")
    assert len(events) == 1
    assert events[0].event_type == EventType.QUERY_RECEIVED
    assert events[0].payload["text"] == "What is RAG?"
    assert events[0].query_id == "qid-1"


@pytest.mark.asyncio
async def test_pg_append_many(pg_store):
    events = [
        query_received("qid-2", "Hello", "cfg-1"),
        retrieval_executed("qid-2", "snap-1", ["c1", "c2"], [0.9, 0.8], 12.5),
        query_completed("qid-2", 250.0),
    ]
    await pg_store.append_many(events)

    retrieved = await pg_store.get_by_query_id("qid-2")
    assert len(retrieved) == 3
    types = [e.event_type for e in retrieved]
    assert EventType.QUERY_RECEIVED in types
    assert EventType.RETRIEVAL_EXECUTED in types
    assert EventType.QUERY_COMPLETED in types


@pytest.mark.asyncio
async def test_pg_get_by_type(pg_store):
    await pg_store.append(query_received("qid-3", "A", "cfg-1"))
    await pg_store.append(document_ingested("doc-1", "file.txt", 5))
    await pg_store.append(query_received("qid-4", "B", "cfg-1"))

    query_events = await pg_store.get_by_type(EventType.QUERY_RECEIVED)
    assert len(query_events) == 2

    doc_events = await pg_store.get_by_type(EventType.DOCUMENT_INGESTED)
    assert len(doc_events) == 1


@pytest.mark.asyncio
async def test_pg_get_by_type_time_range(pg_store):
    t0 = time.time()

    await pg_store.append(
        Event(
            event_type=EventType.QUERY_RECEIVED,
            query_id="old",
            payload={"text": "old", "pipeline_config_id": "cfg"},
            timestamp=t0 - 100,
        )
    )
    await pg_store.append(
        Event(
            event_type=EventType.QUERY_RECEIVED,
            query_id="new",
            payload={"text": "new", "pipeline_config_id": "cfg"},
            timestamp=t0,
        )
    )

    # Only events since t0 - 50
    recent = await pg_store.get_by_type(EventType.QUERY_RECEIVED, since=t0 - 50)
    assert len(recent) == 1
    assert recent[0].query_id == "new"


@pytest.mark.asyncio
async def test_pg_duplicate_event_id_raises(pg_store):
    e = query_received("qid-5", "Test", "cfg-1")
    await pg_store.append(e)
    with pytest.raises(Exception):
        await pg_store.append(e)  # same event_id


@pytest.mark.asyncio
async def test_pg_count(pg_store):
    assert await pg_store.count() == 0
    await pg_store.append(query_received("qid-6", "test", "cfg-1"))
    assert await pg_store.count() == 1
    await pg_store.append(query_received("qid-7", "test2", "cfg-1"))
    assert await pg_store.count() == 2


@pytest.mark.asyncio
async def test_pg_save_and_retrieve_snapshot(pg_store):
    now = time.time()
    await pg_store.save_snapshot(
        snapshot_id="snap-1",
        lancedb_version=3,
        doc_count=10,
        vector_count=50,
        timestamp=now,
        pipeline_config_id="cfg-1",
        label="test-snapshot",
    )

    snap = await pg_store.get_snapshot("snap-1")
    assert snap is not None
    assert snap["lancedb_version"] == 3
    assert snap["label"] == "test-snapshot"


@pytest.mark.asyncio
async def test_pg_get_snapshot_before(pg_store):
    t = time.time()
    await pg_store.save_snapshot("s1", 1, 5, 25, t - 100, "cfg-1")
    await pg_store.save_snapshot("s2", 2, 8, 40, t - 50, "cfg-1")
    await pg_store.save_snapshot("s3", 3, 10, 50, t, "cfg-1")

    # Should return s2, not s3
    snap = await pg_store.get_snapshot_before(t - 10)
    assert snap["snapshot_id"] == "s2"
    assert snap["lancedb_version"] == 2


@pytest.mark.asyncio
async def test_pg_get_snapshot_before_none(pg_store):
    result = await pg_store.get_snapshot_before(time.time())
    assert result is None


@pytest.mark.asyncio
async def test_pg_list_snapshots_ordered(pg_store):
    t = time.time()
    await pg_store.save_snapshot("s1", 1, 0, 0, t - 200, "cfg-1")
    await pg_store.save_snapshot("s2", 2, 0, 0, t - 100, "cfg-1")

    snaps = await pg_store.list_snapshots()
    # list_snapshots returns newest first
    assert snaps[0]["snapshot_id"] == "s2"
    assert snaps[1]["snapshot_id"] == "s1"


@pytest.mark.asyncio
async def test_pg_save_and_get_config(pg_store):
    from rag_timetravel.core.config import PipelineConfig

    cfg = PipelineConfig(model="ollama/gemma3", top_k=6)
    await pg_store.save_config(cfg.config_id, time.time(), cfg.to_json())

    retrieved = await pg_store.get_config(cfg.config_id)
    assert retrieved is not None
    assert retrieved["model"] == "ollama/gemma3"
    assert retrieved["top_k"] == 6


@pytest.mark.asyncio
async def test_pg_get_config_missing(pg_store):
    result = await pg_store.get_config("nonexistent-id")
    assert result is None


@pytest.mark.asyncio
async def test_pg_event_round_trip_all_types(pg_store):
    """Verify every event constructor survives a store round-trip."""
    events = [
        query_received("q1", "test", "cfg"),
        retrieval_executed("q1", "snap-1", ["c1"], [0.95], 10.0),
        generation_executed("q1", "ollama/gemma3", 100, 50, "The answer.", 200.0),
        query_completed("q1", 300.0),
        document_ingested("doc-1", "test.txt", 3),
        index_snapshot_taken("snap-1", 1, 5, 15, "cfg"),
    ]
    await pg_store.append_many(events)

    all_events = await pg_store.get_range(limit=100)
    assert len(all_events) == len(events)

    stored_types = {e.event_type for e in all_events}
    expected_types = {e.event_type for e in events}
    assert stored_types == expected_types


@pytest.mark.asyncio
async def test_pg_retention_prune(pg_store):
    import time

    from rag_timetravel.core.events import Event, EventType
    from rag_timetravel.core.retention import RetentionPolicy, apply_retention

    old = Event(
        event_type=EventType.QUERY_RECEIVED,
        query_id="old-q",
        timestamp=time.time() - 100000,
        payload={"text": "old", "pipeline_config_id": "x"},
    )
    await pg_store.append(old)

    for i in range(4):
        await pg_store.save_snapshot(
            snapshot_id=f"s-{i}",
            lancedb_version=i,
            doc_count=1,
            vector_count=1,
            timestamp=time.time() + i,
            pipeline_config_id="cfg",
        )

    result = await apply_retention(
        pg_store,
        RetentionPolicy(max_snapshots=2, compact_replay_events=False),
    )
    assert result.snapshots_pruned == 2
    assert len(await pg_store.list_snapshots()) == 2
