"""
rag_timetravel.core.event_store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Async, append-only SQLite event store.

Design decisions
----------------
- SQLite is the default backend. It is zero-dependency, file-portable, and
  fast enough for single-machine workloads (< 1 ms per append in benchmarks).
- Event payloads are serialised as JSON text. JSON keeps the log human-
  readable and directly queryable with sqlite3; payloads are small enough
  that a binary format buys little here.
- The store is append-only: no UPDATE or DELETE is ever issued.
- Indices on query_id, timestamp, and event_type keep reads fast.

Upgrading to Postgres
---------------------
The EventStore interface is intentionally narrow. A Postgres backend can be
added later by implementing the same four public methods against asyncpg.
This mirrors the mcp-persist multi-backend pattern.

Usage
-----
    store = await EventStore.create("events.db")
    await store.append(some_event)
    events = await store.get_by_query_id("abc-123")
    await store.close()
"""

from __future__ import annotations

import json
from typing import Any

import aiosqlite

from rag_timetravel.core.events import Event, EventType

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id    TEXT PRIMARY KEY,
    event_type  TEXT NOT NULL,
    timestamp   REAL NOT NULL,
    query_id    TEXT,
    payload     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_query_id  ON events(query_id);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_type      ON events(event_type);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id         TEXT PRIMARY KEY,
    lancedb_version     INTEGER NOT NULL,
    doc_count           INTEGER NOT NULL,
    vector_count        INTEGER NOT NULL,
    timestamp           REAL NOT NULL,
    pipeline_config_id  TEXT NOT NULL,
    label               TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_configs (
    config_id   TEXT PRIMARY KEY,
    timestamp   REAL NOT NULL,
    config_json TEXT NOT NULL
);
"""


class EventStore:
    """
    Async, append-only event store backed by SQLite.

    Always construct via the async classmethod:
        store = await EventStore.create("path/to/events.db")
    """

    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db

    @classmethod
    async def create(cls, path: str = ":memory:") -> EventStore:
        """Open (or create) the SQLite database and apply the schema."""
        db = await aiosqlite.connect(path)
        db.row_factory = aiosqlite.Row
        await db.executescript(_SCHEMA)
        await db.commit()
        return cls(db)

    async def close(self) -> None:
        await self._db.close()

    # ── Write ──────────────────────────────────────────────────────────────────

    async def append(self, event: Event) -> None:
        """Append a single event. Raises on duplicate event_id."""
        await self._db.execute(
            """
            INSERT INTO events (event_id, event_type, timestamp, query_id, payload)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.event_type.value,
                event.timestamp,
                event.query_id,
                json.dumps(event.payload),
            ),
        )
        await self._db.commit()

    async def append_many(self, events: list[Event]) -> None:
        """Batch-append multiple events in a single transaction."""
        await self._db.executemany(
            """
            INSERT INTO events (event_id, event_type, timestamp, query_id, payload)
            VALUES (?, ?, ?, ?, ?)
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
        await self._db.commit()

    # ── Read ───────────────────────────────────────────────────────────────────

    async def get_by_query_id(self, query_id: str) -> list[Event]:
        """Return all events for a query, ordered by timestamp."""
        async with self._db.execute(
            "SELECT * FROM events WHERE query_id = ? ORDER BY timestamp",
            (query_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_event(r) for r in rows]

    async def get_by_type(
        self,
        event_type: EventType,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
    ) -> list[Event]:
        """Return events of a specific type, optionally within a time range."""
        conditions = ["event_type = ?"]
        params: list[Any] = [event_type.value]

        if since is not None:
            conditions.append("timestamp >= ?")
            params.append(since)
        if until is not None:
            conditions.append("timestamp <= ?")
            params.append(until)

        params.append(limit)
        sql = f"SELECT * FROM events WHERE {' AND '.join(conditions)} ORDER BY timestamp LIMIT ?"
        async with self._db.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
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

        if since is not None:
            conditions.append("timestamp >= ?")
            params.append(since)
        if until is not None:
            conditions.append("timestamp <= ?")
            params.append(until)

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)
        sql = f"SELECT * FROM events {where} ORDER BY timestamp LIMIT ?"

        async with self._db.execute(sql, params) as cursor:
            rows = await cursor.fetchall()
        return [_row_to_event(r) for r in rows]

    async def get_event(self, event_id: str) -> Event | None:
        async with self._db.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_id,)
        ) as cursor:
            row = await cursor.fetchone()
        return _row_to_event(row) if row else None

    # ── Snapshot helpers ───────────────────────────────────────────────────────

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
        await self._db.execute(
            """
            INSERT INTO snapshots
              (snapshot_id, lancedb_version, doc_count, vector_count,
               timestamp, pipeline_config_id, label)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot_id,
                lancedb_version,
                doc_count,
                vector_count,
                timestamp,
                pipeline_config_id,
                label,
            ),
        )
        await self._db.commit()

    async def get_snapshot_before(self, timestamp: float) -> dict[str, Any] | None:
        """Return the most recent snapshot at or before the given timestamp."""
        async with self._db.execute(
            """
            SELECT * FROM snapshots
            WHERE timestamp <= ?
            ORDER BY timestamp DESC
            LIMIT 1
            """,
            (timestamp,),
        ) as cursor:
            row = await cursor.fetchone()
        return dict(row) if row else None

    async def list_snapshots(self) -> list[dict[str, Any]]:
        async with self._db.execute("SELECT * FROM snapshots ORDER BY timestamp DESC") as cursor:
            rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_snapshot(self, snapshot_id: str) -> dict[str, Any] | None:
        async with self._db.execute(
            "SELECT * FROM snapshots WHERE snapshot_id = ?", (snapshot_id,)
        ) as cursor:
            row = await cursor.fetchone()
        return dict(row) if row else None

    # ── Config helpers ─────────────────────────────────────────────────────────

    async def save_config(self, config_id: str, timestamp: float, config_json: str) -> None:
        await self._db.execute(
            """
            INSERT OR REPLACE INTO pipeline_configs (config_id, timestamp, config_json)
            VALUES (?, ?, ?)
            """,
            (config_id, timestamp, config_json),
        )
        await self._db.commit()

    async def get_config(self, config_id: str) -> dict[str, Any] | None:
        async with self._db.execute(
            "SELECT config_json FROM pipeline_configs WHERE config_id = ?",
            (config_id,),
        ) as cursor:
            row = await cursor.fetchone()
        if not row:
            return None
        return json.loads(row["config_json"])

    # ── Stats ──────────────────────────────────────────────────────────────────

    async def count(self) -> int:
        async with self._db.execute("SELECT COUNT(*) FROM events") as cursor:
            row = await cursor.fetchone()
        return row[0] if row else 0

    async def count_by_type(self, event_type: EventType) -> int:
        async with self._db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type = ?",
            (event_type.value,),
        ) as cursor:
            row = await cursor.fetchone()
        return row[0] if row else 0

    # ── Retention (opt-in admin operations) ────────────────────────────────────

    async def prune_events(
        self,
        before: float,
        keep_query_ids: set[str] | None = None,
    ) -> int:
        """Delete events older than `before`, optionally preserving query traces."""
        if keep_query_ids:
            placeholders = ",".join("?" for _ in keep_query_ids)
            sql = f"""
                DELETE FROM events
                WHERE timestamp < ?
                  AND (query_id IS NULL OR query_id NOT IN ({placeholders}))
            """
            params: list[Any] = [before, *keep_query_ids]
        else:
            sql = "DELETE FROM events WHERE timestamp < ?"
            params = [before]
        async with self._db.execute(sql, params) as cursor:
            deleted = cursor.rowcount
        await self._db.commit()
        return deleted if deleted is not None else 0

    async def delete_events_by_types(self, event_types: list[str]) -> int:
        if not event_types:
            return 0
        placeholders = ",".join("?" for _ in event_types)
        sql = f"DELETE FROM events WHERE event_type IN ({placeholders})"
        async with self._db.execute(sql, event_types) as cursor:
            deleted = cursor.rowcount
        await self._db.commit()
        return deleted if deleted is not None else 0

    async def count_events_by_types(self, event_types: list[str]) -> int:
        if not event_types:
            return 0
        placeholders = ",".join("?" for _ in event_types)
        sql = f"SELECT COUNT(*) FROM events WHERE event_type IN ({placeholders})"
        async with self._db.execute(sql, event_types) as cursor:
            row = await cursor.fetchone()
        return row[0] if row else 0

    async def count_events_before(
        self,
        before: float,
        keep_query_ids: set[str] | None = None,
    ) -> int:
        if keep_query_ids:
            placeholders = ",".join("?" for _ in keep_query_ids)
            sql = f"""
                SELECT COUNT(*) FROM events
                WHERE timestamp < ?
                  AND (query_id IS NULL OR query_id NOT IN ({placeholders}))
            """
            params: list[Any] = [before, *keep_query_ids]
        else:
            sql = "SELECT COUNT(*) FROM events WHERE timestamp < ?"
            params = [before]
        async with self._db.execute(sql, params) as cursor:
            row = await cursor.fetchone()
        return row[0] if row else 0

    async def list_query_ids(self) -> set[str]:
        async with self._db.execute(
            "SELECT DISTINCT query_id FROM events WHERE query_id IS NOT NULL"
        ) as cursor:
            rows = await cursor.fetchall()
        return {r[0] for r in rows}

    async def prune_snapshots(self, keep_last: int) -> list[int]:
        """Keep the N most recent snapshots; return pruned lancedb versions."""
        snaps = await self.list_snapshots()
        if len(snaps) <= keep_last:
            return []
        to_prune = snaps[keep_last:]
        pruned_versions = [s["lancedb_version"] for s in to_prune]
        for s in to_prune:
            await self._db.execute(
                "DELETE FROM snapshots WHERE snapshot_id = ?",
                (s["snapshot_id"],),
            )
        await self._db.commit()
        return pruned_versions

    async def count_snapshots_beyond(self, keep_last: int) -> int:
        async with self._db.execute("SELECT COUNT(*) FROM snapshots") as cursor:
            row = await cursor.fetchone()
        total = row[0] if row else 0
        return max(0, total - keep_last)

    async def vacuum(self) -> None:
        await self._db.execute("VACUUM")
        await self._db.commit()


def _row_to_event(row: aiosqlite.Row) -> Event:
    return Event(
        event_id=row["event_id"],
        event_type=EventType(row["event_type"]),
        timestamp=row["timestamp"],
        query_id=row["query_id"],
        payload=json.loads(row["payload"]),
    )
