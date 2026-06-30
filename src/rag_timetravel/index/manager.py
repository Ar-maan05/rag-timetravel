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
from rag_timetravel.core.storage import resolve_storage_options
from rag_timetravel.index.embedder import Embedder, get_embedder
from rag_timetravel.retrieval.bm25 import BM25
from rag_timetravel.retrieval.fusion import reciprocal_rank_fusion
from rag_timetravel.retrieval.rerank import RerankCandidate, get_reranker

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
        storage_options: dict[str, str] | None = None,
    ) -> IndexManager:
        """Open (or create) the LanceDB table.

        ``db_path`` may be a local directory or an object-store URI
        (``s3://``, ``gs://``, ``az://``). For cloud URIs, credentials/region
        are resolved from ``storage_options`` merged with the environment;
        time-travel checkout works identically because LanceDB versions the
        dataset manifests in the bucket.
        """
        if embedder is None:
            embedder = get_embedder(config.embedder_model)

        resolved_options = resolve_storage_options(db_path, storage_options)
        if resolved_options is not None:
            db = await lancedb.connect_async(db_path, storage_options=resolved_options)
        else:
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
        retrieval_mode: str | None = None,
        hybrid_alpha: float | None = None,
        reranker: str | None = None,
        candidate_pool: int | None = None,
    ) -> list[ChunkResult]:
        """
        Retrieve the top-k chunks for `query` using the configured strategy.

        Parameters
        ----------
        query:
            Raw query text.
        top_k:
            Number of results. Defaults to config.top_k.
        version:
            If provided, search against this LanceDB table version instead of
            the latest. Used by the ReplayEngine.
        retrieval_mode:
            "vector", "bm25", or "hybrid". Defaults to config.retrieval_mode.
            The ReplayEngine passes the historical config's value so replays
            reproduce the strategy that was active at the time.
        hybrid_alpha:
            Vector/BM25 fusion weight for hybrid mode. Defaults to config.
        reranker:
            Reranker name applied to the candidate pool. Defaults to config.
        candidate_pool:
            Candidates to retrieve before fusion/reranking. Defaults to config
            (0 -> auto: max(top_k * 4, 20)).
        """
        cfg = self._config
        k = top_k or cfg.top_k
        mode = (retrieval_mode or cfg.retrieval_mode or "vector").lower()
        alpha = cfg.hybrid_alpha if hybrid_alpha is None else hybrid_alpha
        reranker_name = cfg.reranker if reranker is None else reranker
        pool = cfg.candidate_pool if candidate_pool is None else candidate_pool
        if pool <= 0:
            pool = max(k * 4, 20)

        if mode not in ("vector", "bm25", "hybrid"):
            raise ValueError(
                f"Unknown retrieval_mode {mode!r}; expected vector, bm25, or hybrid."
            )

        rerank_active = bool(reranker_name) and reranker_name != "none"
        # When fusing or reranking we need a wider candidate pool than k.
        fetch = pool if (mode == "hybrid" or rerank_active) else k

        table = await self._open_table(version)
        rows_by_id: dict[str, dict] = {}
        vector_ranked: list[str] = []
        bm25_ranked: list[str] = []

        # ── Vector leg ──────────────────────────────────────────────────────
        if mode in ("vector", "hybrid"):
            query_vec = (await self._embedder.embed([query]))[0]
            # Include "_distance" explicitly: newer LanceDB warns that it will
            # stop auto-projecting the score column into selected output.
            results = (
                await table.vector_search(query_vec)
                .limit(fetch)
                .select(["chunk_id", "doc_id", "source", "text", "_distance"])
                .to_list()
            )
            for r in results:
                cid = r["chunk_id"]
                rows_by_id[cid] = {
                    "chunk_id": cid,
                    "doc_id": r["doc_id"],
                    "source": r["source"],
                    "text": r["text"],
                    "vscore": float(r.get("_distance", 0.0)),
                }
                vector_ranked.append(cid)

        # ── BM25 (lexical) leg ──────────────────────────────────────────────
        if mode in ("bm25", "hybrid"):
            all_rows = (
                await table.query()
                .select(["chunk_id", "doc_id", "source", "text"])
                .to_list()
            )
            corpus = [(row["chunk_id"], row["text"]) for row in all_rows]
            bm25 = BM25(corpus)
            scored = bm25.search(query, limit=fetch)
            row_lookup = {row["chunk_id"]: row for row in all_rows}
            for cid, s in scored:
                if cid not in rows_by_id:
                    row = row_lookup[cid]
                    rows_by_id[cid] = {
                        "chunk_id": cid,
                        "doc_id": row["doc_id"],
                        "source": row["source"],
                        "text": row["text"],
                    }
                rows_by_id[cid]["bm25score"] = s
                bm25_ranked.append(cid)

        # ── Fuse / order ────────────────────────────────────────────────────
        if mode == "vector":
            ordered = [(cid, rows_by_id[cid]["vscore"]) for cid in vector_ranked]
        elif mode == "bm25":
            ordered = [(cid, rows_by_id[cid]["bm25score"]) for cid in bm25_ranked]
        else:  # hybrid
            ordered = reciprocal_rank_fusion(vector_ranked, bm25_ranked, alpha=alpha)

        # ── Rerank ──────────────────────────────────────────────────────────
        if rerank_active:
            reranker_impl = get_reranker(reranker_name)
            candidates = [
                RerankCandidate(
                    chunk_id=cid,
                    text=rows_by_id[cid]["text"],
                    score=score,
                )
                for cid, score in ordered[:pool]
            ]
            ordered = reranker_impl.rerank(query, candidates)

        # ── Final top-k ─────────────────────────────────────────────────────
        out: list[ChunkResult] = []
        for cid, score in ordered[:k]:
            row = rows_by_id[cid]
            out.append(
                ChunkResult(
                    chunk_id=cid,
                    doc_id=row["doc_id"],
                    source=row["source"],
                    text=row["text"],
                    score=float(score),
                )
            )
        return out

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
