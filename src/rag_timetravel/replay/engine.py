"""
rag_timetravel.replay.engine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ReplayEngine is the core of the time-travel debugging system.

Given a past query_id (or a query text + timestamp), it:
1. Loads the original query's timestamp
2. Finds the index snapshot closest to (but not after) that timestamp
3. Checks out that LanceDB version (read-only, O(1), no data copy)
4. Re-runs retrieval and generation using the pipeline config that was active
5. Returns a ReplayResult with the new events, answer, and chunks

The replay is deterministic: the same snapshot + same query text will always
produce the same retrieval results (generation may differ if the LLM is
non-deterministic at temperature > 0).

Replay events are written to the store with a "replay.*" prefix so they
never pollute the primary query log.

Usage
-----
    engine = ReplayEngine(pipeline)

    # Replay a specific past query
    result = await engine.replay(query_id="abc-123")

    # Replay any text against the index as it existed at a past timestamp
    result = await engine.replay_as_of(
        text="What is the refund policy?",
        as_of=1704067200.0,  # unix timestamp
    )

    print(result.answer)
    print(result.chunks_retrieved)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from rag_timetravel.core.events import Event, EventType
from rag_timetravel.core.pipeline import RAGPipeline, _assemble_context, _build_prompt
from rag_timetravel.index.manager import ChunkResult


@dataclass
class ReplayResult:
    """
    The output of a replay run.

    Attributes
    ----------
    replay_id:
        UUID for this specific replay (not the original query_id).
    original_query_id:
        The query_id this replay was based on, or None for as-of replays.
    query_text:
        The original query text.
    answer:
        The answer produced by replaying through the historical index state.
    chunks_retrieved:
        Chunks returned by the historical index.
    snapshot_id:
        The index snapshot used for retrieval.
    lancedb_version:
        The LanceDB dataset version that was checked out.
    latency_ms:
        End-to-end replay latency.
    events:
        All events emitted during the replay (replay.* prefixed).
    """

    replay_id: str
    original_query_id: str | None
    query_text: str
    answer: str
    chunks_retrieved: list[ChunkResult]
    snapshot_id: str
    lancedb_version: int
    latency_ms: float
    events: list[Event] = field(default_factory=list)


class ReplayEngine:
    """
    Replays past RAG queries against historical index snapshots.

    Parameters
    ----------
    pipeline:
        A live RAGPipeline instance. The engine uses its store and index.
    """

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._pipeline = pipeline
        self._store = pipeline.store
        self._index = pipeline.index
        self._config = pipeline.config

    async def replay(self, query_id: str) -> ReplayResult:
        """
        Re-run a past query against the index state that existed when it ran.

        Parameters
        ----------
        query_id:
            The query_id of a past query in the event store.

        Raises
        ------
        ValueError:
            If the query_id is not found in the event store.
        """
        # Load the original query's events
        original_events = await self._store.get_by_query_id(query_id)
        if not original_events:
            raise ValueError(f"No events found for query_id={query_id!r}")

        # Get original query text and timestamp from the QueryReceived event
        received = next(
            (e for e in original_events if e.event_type == EventType.QUERY_RECEIVED),
            None,
        )
        if received is None:
            raise ValueError(f"QueryReceived event missing for query_id={query_id!r}")

        query_text = received.payload["text"]
        original_timestamp = received.timestamp

        return await self._run_replay(
            query_text=query_text,
            as_of_timestamp=original_timestamp,
            original_query_id=query_id,
        )

    async def replay_as_of(self, text: str, as_of: float) -> ReplayResult:
        """
        Run a query against the index as it existed at `as_of` (unix timestamp).

        Parameters
        ----------
        text:
            Query text to run.
        as_of:
            Unix timestamp. The nearest snapshot at or before this time is used.
        """
        return await self._run_replay(
            query_text=text,
            as_of_timestamp=as_of,
            original_query_id=None,
        )

    # ── Internal ───────────────────────────────────────────────────────────────

    async def _run_replay(
        self,
        query_text: str,
        as_of_timestamp: float,
        original_query_id: str | None,
    ) -> ReplayResult:
        import litellm

        replay_id = str(uuid.uuid4())
        t_start = time.time()

        # Find the snapshot closest to (but not after) as_of_timestamp
        snapshot = await self._store.get_snapshot_before(as_of_timestamp)
        if snapshot is None:
            # No snapshot found, fall back to searching the live index
            # and note the degradation in the result
            snapshot_id = "none"
            lancedb_version = await self._index.current_version()
        else:
            snapshot_id = snapshot["snapshot_id"]
            lancedb_version = snapshot["lancedb_version"]

        # Reconstruct the config that was active at that snapshot first, so the
        # replay reproduces the retrieval *strategy* (mode, fusion weight,
        # reranker) that was live then, not just the generation model.
        config = self._config
        if snapshot:
            config_dict = await self._store.get_config(snapshot["pipeline_config_id"])
            if config_dict:
                from rag_timetravel.core.config import PipelineConfig

                config = PipelineConfig.from_dict(config_dict)

        # Search the historical index version with the historical strategy.
        chunks = await self._index.search(
            query=query_text,
            top_k=config.top_k,
            version=lancedb_version if snapshot else None,
            retrieval_mode=config.retrieval_mode,
            hybrid_alpha=config.hybrid_alpha,
            reranker=config.reranker,
            candidate_pool=config.candidate_pool,
        )

        # Generate answer with the historical config's model
        context = _assemble_context(chunks)
        prompt = _build_prompt(query_text, context)

        response = await litellm.acompletion(
            model=config.model,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = response.choices[0].message.content or ""
        latency_ms = (time.time() - t_start) * 1000

        # Write replay events to the store
        from rag_timetravel.core.events import Event, EventType

        replay_events = [
            Event(
                event_type=EventType.REPLAY_STARTED,
                query_id=replay_id,
                payload={
                    "text": query_text,
                    "original_query_id": original_query_id,
                    "as_of_timestamp": as_of_timestamp,
                    "snapshot_id": snapshot_id,
                    "lancedb_version": lancedb_version,
                },
            ),
            Event(
                event_type=EventType.REPLAY_RETRIEVAL_EXECUTED,
                query_id=replay_id,
                payload={
                    "chunk_ids": [c.chunk_id for c in chunks],
                    "scores": [c.score for c in chunks],
                    "snapshot_id": snapshot_id,
                    "retrieval_mode": config.retrieval_mode,
                    "reranker": config.reranker,
                },
            ),
            Event(
                event_type=EventType.REPLAY_GENERATION_EXECUTED,
                query_id=replay_id,
                payload={"answer": answer, "model": config.model},
            ),
            Event(
                event_type=EventType.REPLAY_COMPLETED,
                query_id=replay_id,
                payload={"latency_ms": latency_ms},
            ),
        ]

        await self._store.append_many(replay_events)

        return ReplayResult(
            replay_id=replay_id,
            original_query_id=original_query_id,
            query_text=query_text,
            answer=answer,
            chunks_retrieved=chunks,
            snapshot_id=snapshot_id,
            lancedb_version=lancedb_version,
            latency_ms=latency_ms,
            events=replay_events,
        )
