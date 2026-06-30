"""
rag_timetravel.core.pipeline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

RAGPipeline is the main entry point for querying and ingesting.

Every operation emits events to the EventStore; this is what makes
time-travel debugging possible. The pipeline itself is stateless between
calls; all state lives in the EventStore and the LanceDB index.

Query flow
----------
1. Emit QueryReceived
2. Search the index (emit RetrievalExecuted)
3. Assemble context string (emit ContextAssembled)
4. Call LLM via litellm (emit GenerationExecuted)
5. Emit QueryCompleted
6. Return QueryResult

Usage
-----
    pipeline = await RAGPipeline.create("./my_project", config)

    # Ingest
    await pipeline.ingest("readme.md", text=open("readme.md").read())

    # Query
    result = await pipeline.query("What does this project do?")
    print(result.answer)
    print(result.query_id)  # use this for replay / diff later
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import litellm

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.event_store import EventStore
from rag_timetravel.core.events import (
    context_assembled,
    generation_executed,
    query_completed,
    query_received,
    retrieval_executed,
)
from rag_timetravel.index.embedder import Embedder
from rag_timetravel.index.manager import ChunkResult, IndexManager

# Silence litellm's verbose logging by default
litellm.suppress_debug_info = True


@dataclass
class QueryResult:
    """The full result of a single RAG query."""

    query_id: str
    query_text: str
    answer: str
    chunks: list[ChunkResult]
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    model: str


class RAGPipeline:
    """
    Orchestrates ingestion and querying, emitting events at every step.

    Always construct via the async classmethod:
        pipeline = await RAGPipeline.create("./data", config)
    """

    def __init__(
        self,
        store: EventStore,
        index: IndexManager,
        config: PipelineConfig,
    ) -> None:
        self._store = store
        self._index = index
        self._config = config

    @classmethod
    async def create(
        cls,
        base_path: str,
        config: PipelineConfig | None = None,
        embedder: Embedder | None = None,
        index_uri: str | None = None,
        storage_options: dict[str, str] | None = None,
    ) -> RAGPipeline:
        """
        Create a pipeline rooted at `base_path`.

        Creates two sub-paths:
            {base_path}/events.db  (SQLite event store)
            {base_path}/lancedb/   (LanceDB vector index)

        Cloud index storage
        --------------------
        Pass ``index_uri`` to place the LanceDB index on an object store while
        keeping the SQLite event log local::

            RAGPipeline.create(
                "./proj",
                index_uri="s3://my-bucket/rag-index",
            )

        Credentials/region come from ``storage_options`` merged with the
        environment (see ``rag_timetravel.core.storage``). Time-travel replay
        works unchanged: LanceDB versions the dataset manifests in the bucket.
        """
        import os

        os.makedirs(base_path, exist_ok=True)

        if config is None:
            config = PipelineConfig()

        store = await EventStore.create(f"{base_path}/events.db")
        index = await IndexManager.create(
            db_path=index_uri or f"{base_path}/lancedb",
            config=config,
            store=store,
            embedder=embedder,
            storage_options=storage_options,
        )

        # Persist config so it can be reconstructed during replay
        await store.save_config(
            config_id=config.config_id,
            timestamp=time.time(),
            config_json=config.to_json(),
        )

        return cls(store, index, config)

    # ── Public API ─────────────────────────────────────────────────────────────

    async def ingest(self, source: str, text: str) -> str:
        """
        Ingest a document. Returns the doc_id.

        Parameters
        ----------
        source:
            Human-readable label (file path, URL, document title).
        text:
            Full document text. Will be chunked per config settings.
        """
        return await self._index.ingest_document(source=source, text=text)

    async def query(self, text: str, top_k: int | None = None) -> QueryResult:
        """
        Run a full RAG query. Emits 5 events to the store.

        Parameters
        ----------
        text:
            The user's question.
        top_k:
            Number of chunks to retrieve. Defaults to the pipeline config's
            ``top_k`` when not given.

        Returns
        -------
        QueryResult with the LLM's answer and retrieved chunks.
        """
        k = top_k if top_k is not None else self._config.top_k
        query_id = str(uuid.uuid4())
        t_start = time.time()

        # ── 1. QueryReceived ───────────────────────────────────────────────────
        await self._store.append(query_received(query_id, text, self._config.config_id))

        # ── 2. Retrieval ───────────────────────────────────────────────────────
        t_ret = time.time()
        snapshot_meta = await self._store.get_snapshot_before(t_start)
        snapshot_id = snapshot_meta["snapshot_id"] if snapshot_meta else "none"

        chunks = await self._index.search(text, top_k=k)
        retrieval_ms = (time.time() - t_ret) * 1000

        await self._store.append(
            retrieval_executed(
                query_id=query_id,
                snapshot_id=snapshot_id,
                chunk_ids=[c.chunk_id for c in chunks],
                scores=[c.score for c in chunks],
                latency_ms=retrieval_ms,
                retrieval_mode=self._config.retrieval_mode,
                reranker=self._config.reranker,
            )
        )

        # ── 3. Context assembly ────────────────────────────────────────────────
        context = _assemble_context(chunks)
        token_count = len(context.split())  # rough word-count proxy

        await self._store.append(
            context_assembled(
                query_id=query_id,
                chunk_ids=[c.chunk_id for c in chunks],
                token_count=token_count,
            )
        )

        # ── 4. Generation ──────────────────────────────────────────────────────
        t_gen = time.time()
        prompt = _build_prompt(text, context)

        response = await litellm.acompletion(
            model=self._config.model,
            messages=[{"role": "user", "content": prompt}],
        )
        gen_ms = (time.time() - t_gen) * 1000

        answer = response.choices[0].message.content or ""
        prompt_tokens, completion_tokens = _extract_token_usage(response)

        await self._store.append(
            generation_executed(
                query_id=query_id,
                model=self._config.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                answer=answer,
                latency_ms=gen_ms,
            )
        )

        # ── 5. Completed ───────────────────────────────────────────────────────
        total_ms = (time.time() - t_start) * 1000
        await self._store.append(query_completed(query_id, total_ms))

        return QueryResult(
            query_id=query_id,
            query_text=text,
            answer=answer,
            chunks=chunks,
            total_latency_ms=total_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self._config.model,
        )

    async def take_snapshot(self, label: str | None = None) -> dict:
        """Manually trigger an index snapshot."""
        return await self._index.take_snapshot(label=label)

    async def update_config(self, config: PipelineConfig) -> None:
        """Persist and activate a new pipeline configuration."""
        self._config = config
        self._index._config = config
        await self._store.save_config(
            config_id=config.config_id,
            timestamp=time.time(),
            config_json=config.to_json(),
        )

    async def aclose(self) -> None:
        """Close the event store and release the index handle."""
        await self._index.close()
        await self._store.close()

    async def get_event_trace(self, query_id: str) -> list[dict]:
        """Return all events for a query as a list of dicts."""
        events = await self._store.get_by_query_id(query_id)
        return [e.to_dict() for e in events]

    @property
    def store(self) -> EventStore:
        return self._store

    @property
    def index(self) -> IndexManager:
        return self._index

    @property
    def config(self) -> PipelineConfig:
        return self._config


# ── Prompt helpers ─────────────────────────────────────────────────────────────


def _assemble_context(chunks: list[ChunkResult]) -> str:
    """Join retrieved chunks into a numbered context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[{i}] (source: {chunk.source})\n{chunk.text}")
    return "\n\n".join(parts)


def _extract_token_usage(response: object) -> tuple[int, int]:
    """Pull (prompt_tokens, completion_tokens) from a litellm response.

    litellm normally returns a ``Usage`` object, but some providers return a
    plain dict or omit usage entirely, so we tolerate all three shapes.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    if isinstance(usage, dict):
        return int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
    return (
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
    )


def _build_prompt(query: str, context: str) -> str:
    return (
        "You are a helpful assistant. Answer the question using only the "
        "provided context. If the context does not contain enough information "
        "to answer, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
