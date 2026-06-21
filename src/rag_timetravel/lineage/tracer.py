"""Explain why retrieval changed between two query runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rag_timetravel.core.events import EventType
from rag_timetravel.diff.comparator import Comparator
from rag_timetravel.index.manager import ChunkRow

if TYPE_CHECKING:
    from rag_timetravel.core.pipeline import RAGPipeline


@dataclass
class SnapshotChunkDiff:
    """Diff between two index versions."""

    chunks_added: list[ChunkRow] = field(default_factory=list)
    chunks_removed: list[ChunkRow] = field(default_factory=list)
    docs_rechunked: list[str] = field(default_factory=list)
    chunks_modified: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunks_added": [_chunk_row_dict(c) for c in self.chunks_added],
            "chunks_removed": [_chunk_row_dict(c) for c in self.chunks_removed],
            "docs_rechunked": self.docs_rechunked,
            "chunks_modified": self.chunks_modified,
        }


@dataclass
class LineageEntry:
    """One lineage explanation line."""

    chunk_id: str
    direction: str
    source: str
    doc_id: str
    explanation: str

    def to_dict(self) -> dict[str, str]:
        return {
            "chunk_id": self.chunk_id,
            "direction": self.direction,
            "source": self.source,
            "doc_id": self.doc_id,
            "explanation": self.explanation,
        }


@dataclass
class LineageReport:
    """Structured lineage report for two query runs."""

    left_query_id: str
    right_query_id: str
    left_snapshot_id: str
    right_snapshot_id: str
    left_version: int
    right_version: int
    entries: list[LineageEntry] = field(default_factory=list)
    snapshot_diff: SnapshotChunkDiff | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "left_query_id": self.left_query_id,
            "right_query_id": self.right_query_id,
            "left_snapshot_id": self.left_snapshot_id,
            "right_snapshot_id": self.right_snapshot_id,
            "left_version": self.left_version,
            "right_version": self.right_version,
            "entries": [e.to_dict() for e in self.entries],
            "snapshot_diff": self.snapshot_diff.to_dict() if self.snapshot_diff else None,
        }

    def to_text(self) -> str:
        lines = [
            f"Lineage: {self.left_query_id} -> {self.right_query_id}",
            f"  Left snapshot:  {self.left_snapshot_id} (v{self.left_version})",
            f"  Right snapshot: {self.right_snapshot_id} (v{self.right_version})",
            "",
        ]
        if not self.entries:
            lines.append("No retrieval changes to explain.")
        for entry in self.entries:
            lines.append(f"  [{entry.direction}] {entry.explanation}")
        return "\n".join(lines)


class LineageTracer:
    """Trace retrieval changes back to ingest events."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._pipeline = pipeline
        self._store = pipeline.store
        self._index = pipeline.index
        self._comparator = Comparator(pipeline)

    async def diff_snapshots(self, version_a: int, version_b: int) -> SnapshotChunkDiff:
        """Compare all chunks between two LanceDB versions."""
        rows_a_list = await self._index.list_chunks(version_a)
        rows_b_list = await self._index.list_chunks(version_b)
        rows_a = {r.chunk_id: r for r in rows_a_list}
        rows_b = {r.chunk_id: r for r in rows_b_list}

        added_ids = set(rows_b) - set(rows_a)
        removed_ids = set(rows_a) - set(rows_b)
        shared_ids = set(rows_a) & set(rows_b)

        chunks_modified: list[dict[str, Any]] = []
        for cid in shared_ids:
            if rows_a[cid].text != rows_b[cid].text:
                chunks_modified.append(
                    {
                        "chunk_id": cid,
                        "source": rows_a[cid].source,
                        "left_text": rows_a[cid].text[:200],
                        "right_text": rows_b[cid].text[:200],
                    }
                )

        docs_a: dict[str, set[str]] = {}
        docs_b: dict[str, set[str]] = {}
        sources_a: dict[str, set[str]] = {}
        sources_b: dict[str, set[str]] = {}
        for row in rows_a_list:
            docs_a.setdefault(row.doc_id, set()).add(row.chunk_id)
            sources_a.setdefault(row.source, set()).add(row.chunk_id)
        for row in rows_b_list:
            docs_b.setdefault(row.doc_id, set()).add(row.chunk_id)
            sources_b.setdefault(row.source, set()).add(row.chunk_id)

        docs_rechunked = [
            doc_id
            for doc_id in set(docs_a) & set(docs_b)
            if docs_a[doc_id] != docs_b[doc_id]
        ]
        for source in set(sources_a) & set(sources_b):
            if sources_a[source] != sources_b[source] and source not in docs_rechunked:
                docs_rechunked.append(source)

        return SnapshotChunkDiff(
            chunks_added=[rows_b[cid] for cid in added_ids],
            chunks_removed=[rows_a[cid] for cid in removed_ids],
            docs_rechunked=docs_rechunked,
            chunks_modified=chunks_modified,
        )

    async def explain(self, left_query_id: str, right_query_id: str) -> LineageReport:
        """Explain retrieval changes between two query runs."""
        diff_report = await self._comparator.compare(left_query_id, right_query_id)

        left_meta = await self._snapshot_for_query(left_query_id)
        right_meta = await self._snapshot_for_query(right_query_id)

        left_snap = left_meta["snapshot"]
        right_snap = right_meta["snapshot"]
        left_version = left_snap["lancedb_version"]
        right_version = right_snap["lancedb_version"]

        snap_diff = await self.diff_snapshots(left_version, right_version)

        rows_by_id: dict[str, ChunkRow] = {}
        for row in snap_diff.chunks_added + snap_diff.chunks_removed:
            rows_by_id[row.chunk_id] = row
        all_rows = await self._index.list_chunks(right_version)
        for row in all_rows:
            rows_by_id.setdefault(row.chunk_id, row)
        all_rows_left = await self._index.list_chunks(left_version)
        for row in all_rows_left:
            rows_by_id.setdefault(row.chunk_id, row)

        since = min(left_snap["timestamp"], right_snap["timestamp"])
        until = max(left_snap["timestamp"], right_snap["timestamp"])
        ingest_events = await self._store.get_by_type(
            EventType.DOCUMENT_INGESTED,
            since=since,
            until=until,
            limit=1000,
        )
        ingests_by_source = {e.payload["source"]: e for e in ingest_events}

        entries: list[LineageEntry] = []

        for chunk_id in diff_report.chunks_removed:
            matched = rows_by_id.get(chunk_id)
            source = matched.source if matched else "unknown"
            doc_id = matched.doc_id if matched else "unknown"
            ingest = ingests_by_source.get(source)
            if ingest:
                explanation = (
                    f"Chunk {chunk_id[:8]}... (source={source}) dropped from top-k "
                    f"after re-ingest at t={ingest.timestamp:.0f}"
                )
            elif doc_id in snap_diff.docs_rechunked:
                explanation = (
                    f"Chunk {chunk_id[:8]}... (source={source}) dropped because "
                    f"document was re-chunked (doc_id={doc_id[:8]}...)"
                )
            else:
                explanation = (
                    f"Chunk {chunk_id[:8]}... (source={source}) dropped between "
                    f"snapshot v{left_version} and v{right_version}"
                )
            entries.append(
                LineageEntry(
                    chunk_id=chunk_id,
                    direction="removed",
                    source=source,
                    doc_id=doc_id,
                    explanation=explanation,
                )
            )

        for chunk_id in diff_report.chunks_added:
            matched = rows_by_id.get(chunk_id)
            source = matched.source if matched else "unknown"
            doc_id = matched.doc_id if matched else "unknown"
            ingest = ingests_by_source.get(source)
            if ingest:
                explanation = (
                    f"Chunk {chunk_id[:8]}... (source={source}) entered top-k "
                    f"after ingest at t={ingest.timestamp:.0f}"
                )
            else:
                explanation = (
                    f"Chunk {chunk_id[:8]}... (source={source}) entered top-k "
                    f"between snapshot v{left_version} and v{right_version}"
                )
            entries.append(
                LineageEntry(
                    chunk_id=chunk_id,
                    direction="added",
                    source=source,
                    doc_id=doc_id,
                    explanation=explanation,
                )
            )

        return LineageReport(
            left_query_id=left_query_id,
            right_query_id=right_query_id,
            left_snapshot_id=left_snap["snapshot_id"],
            right_snapshot_id=right_snap["snapshot_id"],
            left_version=left_version,
            right_version=right_version,
            entries=entries,
            snapshot_diff=snap_diff,
        )

    async def _snapshot_for_query(self, query_id: str) -> dict:
        events = await self._store.get_by_query_id(query_id)
        snapshot_id = "none"
        for e in events:
            if e.event_type in (
                EventType.RETRIEVAL_EXECUTED,
                EventType.REPLAY_RETRIEVAL_EXECUTED,
            ):
                snapshot_id = e.payload.get("snapshot_id", "none")
                break

        if snapshot_id == "none":
            first = events[0] if events else None
            ts = first.timestamp if first else 0.0
            snap = await self._store.get_snapshot_before(ts)
            if not snap:
                raise ValueError(f"No snapshot found for query {query_id!r}")
            return {"snapshot": snap}

        snap = await self._store.get_snapshot(snapshot_id)
        if not snap:
            first = events[0] if events else None
            ts = first.timestamp if first else 0.0
            snap = await self._store.get_snapshot_before(ts)
        if not snap:
            raise ValueError(f"Snapshot {snapshot_id!r} not found for query {query_id!r}")
        return {"snapshot": snap}


def _chunk_row_dict(row: ChunkRow) -> dict[str, str]:
    return {
        "chunk_id": row.chunk_id,
        "doc_id": row.doc_id,
        "source": row.source,
        "text": row.text[:200],
    }
