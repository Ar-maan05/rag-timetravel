"""
rag_timetravel.diff.comparator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Compares two query executions (or replays) and produces a DiffReport.

The diff operates on three axes:
1. Retrieval: which chunks appeared, disappeared, or changed score
2. Answer: semantic similarity + token overlap of the generated answers
3. Latency: how much faster/slower was the second run

Usage
-----
    from rag_timetravel.diff.comparator import Comparator

    cmp = Comparator(pipeline)

    # Compare two stored query_ids
    report = await cmp.compare(left_query_id="abc", right_query_id="xyz")

    # Compare a past query with its live replay
    from rag_timetravel.replay.engine import ReplayEngine
    engine = ReplayEngine(pipeline)
    replay = await engine.replay("abc")
    report = cmp.compare_results(original_result, replay_result)

    print(report.to_text())
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rag_timetravel.core.events import EventType

if TYPE_CHECKING:
    from rag_timetravel.core.pipeline import RAGPipeline


@dataclass
class ChunkDelta:
    """Score change for a chunk that appeared in both results."""

    chunk_id: str
    left_score: float
    right_score: float

    @property
    def delta(self) -> float:
        return self.right_score - self.left_score


@dataclass
class DiffReport:
    """
    Structured comparison between two query executions.

    Attributes
    ----------
    query_text:
        The query text (same for both sides in a replay comparison).
    left_query_id:
        The "before" query_id (or replay_id).
    right_query_id:
        The "after" query_id (or replay_id).
    left_answer:
        The answer produced by the left run.
    right_answer:
        The answer produced by the right run.
    chunks_added:
        chunk_ids present in right but not left.
    chunks_removed:
        chunk_ids present in left but not right.
    chunk_deltas:
        Score changes for chunks that appeared in both.
    answer_similarity:
        Cosine similarity of answer embeddings (0 to 1). 1.0 = identical meaning.
    token_overlap:
        Jaccard similarity on word sets (0 to 1). 1.0 = same words.
    left_latency_ms:
        End-to-end latency of the left run.
    right_latency_ms:
        End-to-end latency of the right run.
    """

    query_text: str
    left_query_id: str
    right_query_id: str
    left_answer: str
    right_answer: str
    chunks_added: list[str] = field(default_factory=list)
    chunks_removed: list[str] = field(default_factory=list)
    chunk_deltas: list[ChunkDelta] = field(default_factory=list)
    answer_similarity: float = 0.0
    token_overlap: float = 0.0
    left_latency_ms: float = 0.0
    right_latency_ms: float = 0.0

    @property
    def latency_delta_ms(self) -> float:
        return self.right_latency_ms - self.left_latency_ms

    @property
    def retrieval_changed(self) -> bool:
        return bool(self.chunks_added or self.chunks_removed)

    def to_dict(self) -> dict:
        return {
            "query_text": self.query_text,
            "left_query_id": self.left_query_id,
            "right_query_id": self.right_query_id,
            "left_answer": self.left_answer,
            "right_answer": self.right_answer,
            "chunks_added": self.chunks_added,
            "chunks_removed": self.chunks_removed,
            "chunk_deltas": [
                {
                    "chunk_id": d.chunk_id,
                    "left_score": d.left_score,
                    "right_score": d.right_score,
                    "delta": d.delta,
                }
                for d in self.chunk_deltas
            ],
            "answer_similarity": self.answer_similarity,
            "token_overlap": self.token_overlap,
            "left_latency_ms": self.left_latency_ms,
            "right_latency_ms": self.right_latency_ms,
            "latency_delta_ms": self.latency_delta_ms,
        }

    def to_text(self) -> str:
        """Human-readable summary for CLI output."""
        lines = [
            f"Query: {self.query_text!r}",
            f"Left:  {self.left_query_id}",
            f"Right: {self.right_query_id}",
            "",
            f"Retrieval changed: {self.retrieval_changed}",
            f"  Chunks added:   {len(self.chunks_added)}",
            f"  Chunks removed: {len(self.chunks_removed)}",
            f"  Score deltas:   {len(self.chunk_deltas)}",
            "",
            f"Answer similarity (embedding cosine): {self.answer_similarity:.3f}",
            f"Token overlap (Jaccard):               {self.token_overlap:.3f}",
            "",
            f"Left latency:  {self.left_latency_ms:.1f} ms",
            f"Right latency: {self.right_latency_ms:.1f} ms",
            f"Delta:         {self.latency_delta_ms:+.1f} ms",
            "",
            "── Left answer ─────────────────────────────────────────────────",
            self.left_answer,
            "",
            "── Right answer ────────────────────────────────────────────────",
            self.right_answer,
        ]
        return "\n".join(lines)


class Comparator:
    """
    Compares two query executions by reading their events from the store.

    Parameters
    ----------
    pipeline:
        A live RAGPipeline. The comparator uses its store and embedder.
    """

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._store = pipeline.store
        self._index = pipeline.index

    async def compare(self, left_query_id: str, right_query_id: str) -> DiffReport:
        """
        Compare two query_ids (or replay_ids) stored in the event log.

        Reads their events to extract answers, chunk_ids, scores, and latency,
        then runs the full diff.
        """
        left = await self._extract_query_data(left_query_id)
        right = await self._extract_query_data(right_query_id)

        return await self._diff(
            query_text=left["query_text"] or right["query_text"],
            left_query_id=left_query_id,
            right_query_id=right_query_id,
            left_answer=left["answer"],
            right_answer=right["answer"],
            left_chunks=left["chunk_scores"],
            right_chunks=right["chunk_scores"],
            left_latency_ms=left["latency_ms"],
            right_latency_ms=right["latency_ms"],
        )

    async def _extract_query_data(self, query_id: str) -> dict:
        """Pull answer, chunks, latency out of the event log for a query_id."""
        events = await self._store.get_by_query_id(query_id)
        data: dict = {
            "query_text": None,
            "answer": "",
            "chunk_scores": {},
            "latency_ms": 0.0,
        }

        for e in events:
            if e.event_type in (EventType.QUERY_RECEIVED, EventType.REPLAY_STARTED):
                data["query_text"] = e.payload.get("text") or data["query_text"]
            elif e.event_type in (
                EventType.RETRIEVAL_EXECUTED,
                EventType.REPLAY_RETRIEVAL_EXECUTED,
            ):
                ids = e.payload.get("chunk_ids", [])
                scores = e.payload.get("scores", [])
                data["chunk_scores"] = dict(zip(ids, scores))
            elif e.event_type in (
                EventType.GENERATION_EXECUTED,
                EventType.REPLAY_GENERATION_EXECUTED,
            ):
                data["answer"] = e.payload.get("answer", "")
            elif e.event_type in (
                EventType.QUERY_COMPLETED,
                EventType.REPLAY_COMPLETED,
            ):
                data["latency_ms"] = e.payload.get("total_latency_ms", 0.0) or e.payload.get(
                    "latency_ms", 0.0
                )

        return data

    async def _diff(
        self,
        query_text: str,
        left_query_id: str,
        right_query_id: str,
        left_answer: str,
        right_answer: str,
        left_chunks: dict[str, float],
        right_chunks: dict[str, float],
        left_latency_ms: float,
        right_latency_ms: float,
    ) -> DiffReport:
        left_ids = set(left_chunks)
        right_ids = set(right_chunks)

        chunks_added = list(right_ids - left_ids)
        chunks_removed = list(left_ids - right_ids)
        shared_ids = left_ids & right_ids

        chunk_deltas = [
            ChunkDelta(
                chunk_id=cid,
                left_score=left_chunks[cid],
                right_score=right_chunks[cid],
            )
            for cid in shared_ids
        ]

        # Answer similarity via embedding cosine
        answer_similarity = await self._embedding_similarity(left_answer, right_answer)

        # Token overlap (Jaccard on word sets)
        token_overlap = _jaccard(left_answer, right_answer)

        return DiffReport(
            query_text=query_text or "",
            left_query_id=left_query_id,
            right_query_id=right_query_id,
            left_answer=left_answer,
            right_answer=right_answer,
            chunks_added=chunks_added,
            chunks_removed=chunks_removed,
            chunk_deltas=chunk_deltas,
            answer_similarity=answer_similarity,
            token_overlap=token_overlap,
            left_latency_ms=left_latency_ms,
            right_latency_ms=right_latency_ms,
        )

    async def _embedding_similarity(self, a: str, b: str) -> float:
        """Cosine similarity between the embeddings of two strings."""
        if not a or not b:
            return 0.0
        try:
            vecs = await self._index._embedder.embed([a, b])
            return float(_cosine(vecs[0], vecs[1]))
        except Exception:
            # Fall back gracefully if embedding fails
            return _jaccard(a, b)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _jaccard(a: str, b: str) -> float:
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)
