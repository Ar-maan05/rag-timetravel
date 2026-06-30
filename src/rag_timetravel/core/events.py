"""
rag_timetravel.core.events
~~~~~~~~~~~~~~~~~~~~~~~~~~

Immutable event dataclasses that form the source of truth for the pipeline.

Every action the RAG pipeline takes (ingestion, retrieval, generation)
produces one or more Events that are appended to the EventStore. Nothing is
ever updated or deleted; the log is append-only.

Event hierarchy
---------------
Pipeline events (tied to a query_id):
    QueryReceived       → a query entered the pipeline
    RetrievalExecuted   → vector search completed
    ContextAssembled    → chunks merged into a prompt context
    GenerationExecuted  → LLM produced an answer
    QueryCompleted      → full round-trip finished

Index events (not tied to a query):
    DocumentIngested    → a document was chunked + embedded + written
    IndexSnapshotTaken  → a point-in-time snapshot of the index was recorded
"""

from __future__ import annotations

import sys
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    # Fallback for Python 3.10
    class StrEnum(str, Enum):
        pass


class EventType(StrEnum):
    # ── Query pipeline ────────────────────────────────────────────────────────
    QUERY_RECEIVED = "query.received"
    RETRIEVAL_EXECUTED = "retrieval.executed"
    CONTEXT_ASSEMBLED = "context.assembled"
    GENERATION_EXECUTED = "generation.executed"
    QUERY_COMPLETED = "query.completed"

    # ── Index management ──────────────────────────────────────────────────────
    DOCUMENT_INGESTED = "document.ingested"
    INDEX_SNAPSHOT_TAKEN = "index.snapshot_taken"

    # ── Replay (same pipeline but tagged separately so they don't pollute the
    #    primary query log) ───────────────────────────────────────────────────
    REPLAY_STARTED = "replay.started"
    REPLAY_RETRIEVAL_EXECUTED = "replay.retrieval_executed"
    REPLAY_GENERATION_EXECUTED = "replay.generation_executed"
    REPLAY_COMPLETED = "replay.completed"


@dataclass(frozen=True)
class Event:
    """
    Base immutable event.

    All pipeline actions are represented as Events. They are never mutated
    after creation; the EventStore appends them to SQLite as-is.

    Attributes
    ----------
    event_id:
        UUID4 string, unique per event.
    event_type:
        One of the EventType enum values.
    timestamp:
        Unix epoch float (UTC). Defaults to now.
    query_id:
        The query this event belongs to, or None for index events.
    payload:
        Arbitrary dict of event-specific data. Serialised as JSON text by
        the EventStore.
    """

    event_type: EventType
    payload: dict[str, Any]
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    query_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp,
            "query_id": self.query_id,
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Event:
        return cls(
            event_id=d["event_id"],
            event_type=EventType(d["event_type"]),
            timestamp=d["timestamp"],
            query_id=d.get("query_id"),
            payload=d["payload"],
        )


# ── Typed constructors (preferred over raw Event() calls) ─────────────────────


def query_received(query_id: str, text: str, pipeline_config_id: str) -> Event:
    return Event(
        event_type=EventType.QUERY_RECEIVED,
        query_id=query_id,
        payload={
            "text": text,
            "pipeline_config_id": pipeline_config_id,
        },
    )


def retrieval_executed(
    query_id: str,
    snapshot_id: str,
    chunk_ids: list[str],
    scores: list[float],
    latency_ms: float,
    retrieval_mode: str = "vector",
    reranker: str = "none",
) -> Event:
    return Event(
        event_type=EventType.RETRIEVAL_EXECUTED,
        query_id=query_id,
        payload={
            "snapshot_id": snapshot_id,
            "chunk_ids": chunk_ids,
            "scores": scores,
            "latency_ms": latency_ms,
            "retrieval_mode": retrieval_mode,
            "reranker": reranker,
        },
    )


def context_assembled(
    query_id: str,
    chunk_ids: list[str],
    token_count: int,
) -> Event:
    return Event(
        event_type=EventType.CONTEXT_ASSEMBLED,
        query_id=query_id,
        payload={
            "chunk_ids": chunk_ids,
            "token_count": token_count,
        },
    )


def generation_executed(
    query_id: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    answer: str,
    latency_ms: float,
) -> Event:
    return Event(
        event_type=EventType.GENERATION_EXECUTED,
        query_id=query_id,
        payload={
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "answer": answer,
            "latency_ms": latency_ms,
        },
    )


def query_completed(query_id: str, total_latency_ms: float) -> Event:
    return Event(
        event_type=EventType.QUERY_COMPLETED,
        query_id=query_id,
        payload={"total_latency_ms": total_latency_ms},
    )


def document_ingested(
    doc_id: str,
    source: str,
    chunk_count: int,
) -> Event:
    return Event(
        event_type=EventType.DOCUMENT_INGESTED,
        payload={
            "doc_id": doc_id,
            "source": source,
            "chunk_count": chunk_count,
        },
    )


def index_snapshot_taken(
    snapshot_id: str,
    lancedb_version: int,
    doc_count: int,
    vector_count: int,
    pipeline_config_id: str,
    label: str | None = None,
) -> Event:
    return Event(
        event_type=EventType.INDEX_SNAPSHOT_TAKEN,
        payload={
            "snapshot_id": snapshot_id,
            "lancedb_version": lancedb_version,
            "doc_count": doc_count,
            "vector_count": vector_count,
            "pipeline_config_id": pipeline_config_id,
            "label": label,
        },
    )
