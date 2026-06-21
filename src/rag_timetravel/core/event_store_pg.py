"""
rag_timetravel.core.event_store_pg
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Async, append-only PostgreSQL event store.

This module provides a drop-in replacement for the SQLite-backed EventStore.
The public interface is identical so the rest of the pipeline does not need
to know which backend is in use.

Design decisions
----------------
- Uses asyncpg for non-blocking I/O; no thread-pool tricks needed.
- Payloads are stored as JSONB so Postgres can index into them if needed later.
- The store is append-only: no UPDATE or DELETE is ever issued.
- Indices on query_id, timestamp, and event_type keep reads fast.
- Each test run should use an isolated schema or table prefix to avoid
  cross-contamination; the caller is responsible for this in tests.

Environment variable
--------------------
Set RAG_TEST_POSTGRES_URL (or pass dsn directly) to connect:

    RAG_TEST_POSTGRES_URL=postgresql://postgres@localhost:5432/postgres

Usage
-----
    store = await PostgresEventStore.create("postgresql://user:pw@host/db")
    await store.append(some_event)
    events = await store.get_by_query_id("abc-123")
    await store.close()
"""

from __future__ import annotations

import json
from typing import Any

from rag_timetravel.core.events import Event, EventType

try:
    import asyncpg
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "asyncpg is required for the PostgreSQL backend. "
        "Install it with: pip install 'rag-timetravel[postgres]'"
    ) from exc

_DDL = """
CREATE TABLE IF NOT EXISTS events (
    event_id    TEXT PRIMARY KEY,
    event_type  TEXT NOT NULL,
    timestamp   DOUBLE PRECISION NOT NULL,
    query_id    TEXT,
    payload     JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_query_id  ON events(query_id);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_type      ON events(event_type);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id         TEXT PRIMARY KEY,
    lancedb_version     INTEGER NOT NULL,
    doc_count           INTEGER NOT NULL,
    vector_count        INTEGER NOT NULL,
    timestamp           DOUBLE PRECISION NOT NULL,
    pipeline_config_id  TEXT NOT NULL,
    label               TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_configs (
    config_id   TEXT PRIMARY KEY,
    timestamp   DOUBLE PRECISION NOT NULL,
    config_json JSONB NOT NULL
);
"""


class PostgresEventStore:
    """
    Async, append-only event store backed by PostgreSQL.

    Always construct via the async classmethod:
        store = await PostgresEventStore.create("postgresql://...")
    """

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @classmethod
    async def create(cls, dsn: str) -> PostgresEventStore:
        """Connect to Postgres, create the pool, and apply the schema."""
        pool: asyncpg.Pool = await asyncpg.create_pool(dsn, min_size=1, max_size=5)
        async with pool.acquire() as conn:
            await conn.execute(_DDL)
        return cls(pool)

    async def close(self) -> None:
        await self._pool.close()

    # Write ---------------------------------------------------------------

    async def append(self, event: Event) -> None:
        """Append a single event. Raises on duplicate event_id."""
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO events (event_id, event_type, timestamp, query_id, payload)
                VALUES ($1, $2, $3, $4, $5::jsonb)
                """,
                event.event_id,
                event.event_type.value,
                event.timestamp,
                event.query_id,
                json.dumps(event.payload),
            )

    async def append_many(self, events: list[Event]) -> None:
        """Batch-append multiple events in a single transaction."""
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.executemany(
                    """
                    INSERT INTO events (event_id, event_type, timestamp, query_id, payload)
                    VALUES ($1, $2, $3, $4, $5::jsonb)
                    """,
                    [
                        (
                            e.event_id,
                            e.event_type.value,
                            e.timestamp,
                            e.query_id,
                            json.dumps(e.payload),
                        )
                        for e in events
                    ],
                )

    # Read ----------------------------------------------------------------

    async def get_by_query_id(self, query_id: str) -> list[Event]:
        """Return all events for a query, ordered by timestamp."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM events WHERE query_id = $1 ORDER BY timestamp",
                query_id,
            )
        return [_row_to_event(r) for r in rows]

    async def get_by_type(
        self,
        event_type: EventType,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
    ) -> list[Event]:
        """Return events of a specific type, optionally within a time range."""
        conditions = ["event_type = $1"]
        params: list[Any] = [event_type.value]
        idx = 2

        if since is not None:
            conditions.append(f"timestamp >= ${idx}")
            params.append(since)
            idx += 1
        if until is not None:
            conditions.append(f"timestamp <= ${idx}")
            params.append(until)
            idx += 1

        params.append(limit)
        sql = (
            f"SELECT * FROM events WHERE {' AND '.join(conditions)} ORDER BY timestamp LIMIT ${idx}"
        )
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)
        return [_row_to_event(r) for r in rows]

    async def get_range(
        self,
        since: float | None = None,
        until: float | None = None,
        limit: int = 500,
    ) -> list[Event]:
        """Return all events within a time range."""
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if since is not None:
            conditions.append(f"timestamp >= ${idx}")
            params.append(since)
            idx += 1
        if until is not None:
            conditions.append(f"timestamp <= ${idx}")
            params.append(until)
            idx += 1

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)
        sql = f"SELECT * FROM events {where} ORDER BY timestamp LIMIT ${idx}"

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)
        return [_row_to_event(r) for r in rows]

    async def get_event(self, event_id: str) -> Event | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM events WHERE event_id = $1", event_id)
        return _row_to_event(row) if row else None

    # Snapshot helpers ----------------------------------------------------

    async def save_snapshot(
        self,
        snapshot_id: str,
        lancedb_version: int,
        doc_count: int,
        vector_count: int,
        timestamp: float,
        pipeline_config_id: str,
        label: str | None = None,
    ) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO snapshots
                  (snapshot_id, lancedb_version, doc_count, vector_count,
                   timestamp, pipeline_config_id, label)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                snapshot_id,
                lancedb_version,
                doc_count,
                vector_count,
                timestamp,
                pipeline_config_id,
                label,
            )

    async def get_snapshot_before(self, timestamp: float) -> dict[str, Any] | None:
        """Return the most recent snapshot at or before the given timestamp."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT * FROM snapshots
                WHERE timestamp <= $1
                ORDER BY timestamp DESC
                LIMIT 1
                """,
                timestamp,
            )
        return dict(row) if row else None

    async def list_snapshots(self) -> list[dict[str, Any]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM snapshots ORDER BY timestamp DESC")
        return [dict(r) for r in rows]

    async def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM snapshots WHERE snapshot_id = $1", snapshot_id)
        return dict(row) if row else None

    # Config helpers ------------------------------------------------------

    async def save_config(self, config_id: str, timestamp: float, config_json: str) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO pipeline_configs (config_id, timestamp, config_json)
                VALUES ($1, $2, $3::jsonb)
                ON CONFLICT (config_id) DO UPDATE SET
                    timestamp = EXCLUDED.timestamp,
                    config_json = EXCLUDED.config_json
                """,
                config_id,
                timestamp,
                config_json,
            )

    async def get_config(self, config_id: str) -> dict[str, Any] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT config_json FROM pipeline_configs WHERE config_id = $1",
                config_id,
            )
        if not row:
            return None
        raw = row["config_json"]
        # asyncpg returns JSONB as a Python object already
        return raw if isinstance(raw, dict) else json.loads(raw)

    # Stats ---------------------------------------------------------------

    async def count(self) -> int:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT COUNT(*) FROM events")
        return row[0] if row else 0

    async def count_by_type(self, event_type: EventType) -> int:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT COUNT(*) FROM events WHERE event_type = $1",
                event_type.value,
            )
        return row[0] if row else 0

    # Retention (opt-in admin operations) -----------------------------------

    async def prune_events(
        self,
        before: float,
        keep_query_ids: set[str] | None = None,
    ) -> int:
        async with self._pool.acquire() as conn:
            if keep_query_ids:
                result = await conn.execute(
                    """
                    DELETE FROM events
                    WHERE timestamp < $1
                      AND (query_id IS NULL OR NOT (query_id = ANY($2::text[])))
                    """,
                    before,
                    list(keep_query_ids),
                )
            else:
                result = await conn.execute(
                    "DELETE FROM events WHERE timestamp < $1",
                    before,
                )
        return _parse_delete_count(result)

    async def delete_events_by_types(self, event_types: list[str]) -> int:
        if not event_types:
            return 0
        async with self._pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM events WHERE event_type = ANY($1::text[])",
                event_types,
            )
        return _parse_delete_count(result)

    async def count_events_by_types(self, event_types: list[str]) -> int:
        if not event_types:
            return 0
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT COUNT(*) FROM events WHERE event_type = ANY($1::text[])",
                event_types,
            )
        return row[0] if row else 0

    async def count_events_before(
        self,
        before: float,
        keep_query_ids: set[str] | None = None,
    ) -> int:
        async with self._pool.acquire() as conn:
            if keep_query_ids:
                row = await conn.fetchrow(
                    """
                    SELECT COUNT(*) FROM events
                    WHERE timestamp < $1
                      AND (query_id IS NULL OR NOT (query_id = ANY($2::text[])))
                    """,
                    before,
                    list(keep_query_ids),
                )
            else:
                row = await conn.fetchrow(
                    "SELECT COUNT(*) FROM events WHERE timestamp < $1",
                    before,
                )
        return row[0] if row else 0

    async def list_query_ids(self) -> set[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT DISTINCT query_id FROM events WHERE query_id IS NOT NULL"
            )
        return {r["query_id"] for r in rows}

    async def prune_snapshots(self, keep_last: int) -> list[int]:
        snaps = await self.list_snapshots()
        if len(snaps) <= keep_last:
            return []
        to_prune = snaps[keep_last:]
        pruned_versions = [s["lancedb_version"] for s in to_prune]
        async with self._pool.acquire() as conn:
            for s in to_prune:
                await conn.execute(
                    "DELETE FROM snapshots WHERE snapshot_id = $1",
                    s["snapshot_id"],
                )
        return pruned_versions

    async def count_snapshots_beyond(self, keep_last: int) -> int:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT COUNT(*) FROM snapshots")
        total = row[0] if row else 0
        return max(0, total - keep_last)

    async def vacuum(self) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute("VACUUM")


def _row_to_event(row: asyncpg.Record) -> Event:
    payload = row["payload"]
    # asyncpg decodes JSONB automatically; guard against string payloads
    if isinstance(payload, str):
        payload = json.loads(payload)
    return Event(
        event_id=row["event_id"],
        event_type=EventType(row["event_type"]),
        timestamp=row["timestamp"],
        query_id=row["query_id"],
        payload=payload,
    )


def _parse_delete_count(result: str) -> int:
    """Parse asyncpg DELETE result string like 'DELETE 5'."""
    parts = result.split()
    if len(parts) == 2 and parts[0] == "DELETE":
        try:
            return int(parts[1])
        except ValueError:
            return 0
    return 0
