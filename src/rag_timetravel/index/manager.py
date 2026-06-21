"""
rag_timetravel.index.manager
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

IndexManager wraps LanceDB and owns all reads/writes to the vector table.

Key design: snapshots are free
-------------------------------
LanceDB's versioned storage means every write creates a new dataset version
automatically. A "snapshot" in rag-timetravel is just a metadata record that
maps a human-meaningful label + timestamp → LanceDB version integer.

When the ReplayEngine needs to reconstruct the index as it existed at time T,
it calls IndexManager.search(..., version=n). That opens a separate table
handle and pins it to dataset version n via LanceDB's native checkout(), a
read-only view with no data copy. The live table handle is left untouched.

Chunk schema (PyArrow)
-----------------------
    chunk_id  : string   (UUID per chunk)
    doc_id    : string   (parent document UUID)
    source    : string   (file path or URL)
    text      : string   (raw chunk text)
    vector    : fixed_size_list<float32>[dim]

Usage
-----
    mgr = await IndexManager.create("./lancedb_data", config, store)
    await mgr.ingest_document("./readme.md", text="...")
    snapshot = await mgr.take_snapshot(label="after-v1-docs")
    results = await mgr.search("How does replay work?", top_k=4)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

import lancedb
import pyarrow as pa

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.events import (
    EventType,
    document_ingested,
    index_snapshot_taken,
)
from rag_timetravel.index.embedder import Embedder, get_embedder

if TYPE_CHECKING:
    from rag_timetravel.core.event_store import EventStore


@dataclass
class ChunkResult:
    """A retrieved chunk with its relevance score."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    score: float


@dataclass
class ChunkRow:
    """A chunk row from a full-table scan (optionally with its embedding vector)."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    vector: list[float] | None = None


class IndexManager:
    """
    Manages the LanceDB vector table and exposes ingest / search / snapshot.

    Always construct via the async classmethod:
        mgr = await IndexManager.create(db_path, config, store)
    """

    def __init__(
        self,
        table: lancedb.table.Table,
        config: PipelineConfig,
        store: EventStore,
        embedder: Embedder,
        _db: lancedb.DBConnection,
    ) -> None:
        self._table = table
        self._config = config
        self._store = store
        self._embedder = embedder
        self._db = _db
        self._doc_count = 0  # tracks docs since last auto-snapshot

    @classmethod
    async def create(
        cls,
        db_path: str,
        config: PipelineConfig,
        store: EventStore,
        embedder: Embedder | None = None,
    ) -> IndexManager:
        """Open (or create) the LanceDB table."""
        if embedder is None:
            embedder = get_embedder(config.embedder_model)

        db = await lancedb.connect_async(db_path)

        schema = pa.schema(
            [
                pa.field("chunk_id", pa.string()),
                pa.field("doc_id", pa.string()),
                pa.field("source", pa.string()),
                pa.field("text", pa.string()),
                pa.field(
                    "vector",
                    pa.list_(pa.float32(), embedder.dim),
                ),
            ]
        )

        # Detect existing tables across different LanceDB SDK versions
        if hasattr(db, "list_tables"):
            res = await db.list_tables()
            if isinstance(res, list):
                existing = res
            elif hasattr(res, "tables"):
                existing = res.tables
            else:
                existing = list(res)
        elif hasattr(db, "table_names"):
            existing = await db.table_names()
        else:
            existing = []

        if config.table_name in existing:
            table = await db.open_table(config.table_name)
        else:
            table = await db.create_table(config.table_name, schema=schema)

        mgr = cls(table, config, store, embedder, db)
        # Seed the auto-snapshot counter from the durable log so the policy
        # survives restarts (the counter is otherwise process-local).
        mgr._doc_count = await store.count_by_type(EventType.DOCUMENT_INGESTED)
        return mgr

    # ── Ingestion ──────────────────────────────────────────────────────────────

    async def ingest_document(
        self,
        source: str,
        text: str,
        doc_id: str | None = None,
    ) -> str:
        """
        Chunk, embed, and write a document to the index.

        Parameters
        ----------
        source:
            Human-readable identifier (file path, URL, etc.).
        text:
            Full document text.
        doc_id:
            Optional pre-assigned UUID. Generated if omitted.

        Returns
        -------
        doc_id of the ingested document.
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())

        chunks = _chunk_text(
            text,
            chunk_size=self._config.chunk_size,
            overlap=self._config.chunk_overlap,
        )

        if not chunks:
            return doc_id

        vectors = await self._embedder.embed(chunks)

        rows = [
            {
                "chunk_id": str(uuid.uuid4()),
                "doc_id": doc_id,
                "source": source,
                "text": chunk,
                "vector": vector,
            }
            for chunk, vector in zip(chunks, vectors)
        ]

        await self._table.add(rows)

        # Emit event
        event = document_ingested(doc_id, source, len(chunks))
        await self._store.append(event)

        # Auto-snapshot if configured
        self._doc_count += 1
        if (
            self._config.auto_snapshot_every > 0
            and self._doc_count % self._config.auto_snapshot_every == 0
        ):
            await self.take_snapshot(label=f"auto-{self._doc_count}-docs")

        return doc_id

    async def _open_table(self, version: int | None = None) -> lancedb.table.Table:
        """Return a table handle, optionally pinned to a historical version."""
        if version is None:
            return self._table
        table = await self._db.open_table(self._config.table_name)
        await table.checkout(version)
        return table

    # ── Search ─────────────────────────────────────────────────────────────────

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        version: int | None = None,
    ) -> list[ChunkResult]:
        """
        Embed `query` and return the top-k most similar chunks.

        Parameters
        ----------
        query:
            Raw query text.
        top_k:
            Number of results. Defaults to config.top_k.
        version:
            If provided, search against this LanceDB table version instead of
            the latest. Used by the ReplayEngine.
        """
        k = top_k or self._config.top_k
        vectors = await self._embedder.embed([query])
        query_vec = vectors[0]

        table = await self._open_table(version)

        # Include "_distance" explicitly: newer LanceDB warns that it will stop
        # auto-projecting the score column into selected output.
        results = (
            await table.vector_search(query_vec)
            .limit(k)
            .select(["chunk_id", "doc_id", "source", "text", "_distance"])
            .to_list()
        )

        return [
            ChunkResult(
                chunk_id=r["chunk_id"],
                doc_id=r["doc_id"],
                source=r["source"],
                text=r["text"],
                score=float(r.get("_distance", 0.0)),
            )
            for r in results
        ]

    async def list_chunks(
        self,
        version: int | None = None,
        include_vector: bool = False,
    ) -> list[ChunkRow]:
        """
        Scan the full table (optionally at a historical version) and return
        every chunk's metadata.
        """
        table = await self._open_table(version)
        columns = ["chunk_id", "doc_id", "source", "text"]
        if include_vector:
            columns.append("vector")

        rows = await table.query().select(columns).to_list()
        result: list[ChunkRow] = []
        for row in rows:
            vector = None
            if include_vector:
                raw = row.get("vector")
                if raw is not None:
                    vector = [float(v) for v in raw]
            result.append(
                ChunkRow(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    source=row["source"],
                    text=row["text"],
                    vector=vector,
                )
            )
        return result

    # ── Snapshots ──────────────────────────────────────────────────────────────

    async def take_snapshot(self, label: str | None = None) -> dict:
        """
        Record the current LanceDB version as a named snapshot.

        Returns the snapshot metadata dict.
        """
        snapshot_id = str(uuid.uuid4())
        now = time.time()

        # LanceDB version is the current dataset version integer
        lancedb_version = await self._table.version()
        row_count = await self._table.count_rows()
        # Durable document count from the event log (not the in-memory counter).
        doc_count = await self._store.count_by_type(EventType.DOCUMENT_INGESTED)

        await self._store.save_snapshot(
            snapshot_id=snapshot_id,
            lancedb_version=lancedb_version,
            doc_count=doc_count,
            vector_count=row_count,
            timestamp=now,
            pipeline_config_id=self._config.config_id,
            label=label,
        )

        event = index_snapshot_taken(
            snapshot_id=snapshot_id,
            lancedb_version=lancedb_version,
            doc_count=doc_count,
            vector_count=row_count,
            pipeline_config_id=self._config.config_id,
            label=label,
        )
        await self._store.append(event)

        return {
            "snapshot_id": snapshot_id,
            "lancedb_version": lancedb_version,
            "doc_count": doc_count,
            "vector_count": row_count,
            "timestamp": now,
            "label": label,
            "pipeline_config_id": self._config.config_id,
        }

    async def current_version(self) -> int:
        return await self._table.version()

    async def close(self) -> None:
        """Release the LanceDB table handle."""
        try:
            self._table.close()
        except Exception:
            pass


# ── Text chunking ──────────────────────────────────────────────────────────────


def _chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Split text into overlapping word-count chunks.

    This is a simple word-boundary chunker. For production use you may want to
    replace this with a token-aware chunker (e.g. tiktoken-based).
    """
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks
