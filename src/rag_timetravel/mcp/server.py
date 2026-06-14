"""
rag_timetravel.mcp.server
~~~~~~~~~~~~~~~~~~~~~~~~~

Model Context Protocol (MCP) server for rag-timetravel.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def create_mcp_server(project_path: str) -> Any:
    """
    Create a FastMCP server wrapping the RAGPipeline at project_path.
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError(
            "mcp is required for the MCP server backend. "
            "Install it with: pip install 'rag-timetravel[mcp]'"
        ) from exc

    from contextlib import asynccontextmanager

    from rag_timetravel.core.config import PipelineConfig
    from rag_timetravel.core.pipeline import RAGPipeline

    _pipeline: RAGPipeline | None = None

    async def get_pipeline() -> RAGPipeline:
        nonlocal _pipeline
        if _pipeline is None:
            _pipeline = await RAGPipeline.create(project_path, PipelineConfig())
        return _pipeline

    @asynccontextmanager
    async def app_lifespan(server: FastMCP):
        try:
            yield
        finally:
            nonlocal _pipeline
            if _pipeline is not None:
                await _pipeline.aclose()
                _pipeline = None

    mcp = FastMCP("rag-timetravel", lifespan=app_lifespan)

    @mcp.tool()
    async def ingest(source: str, text: str) -> str:
        """
        Ingest a document into the RAG pipeline.

        Parameters
        ----------
        source:
            Source identifier (e.g. file path, title).
        text:
            Content of the document.
        """
        pipeline = await get_pipeline()
        doc_id = await pipeline.ingest(source, text)
        return f"Ingested document successfully. ID: {doc_id}"

    @mcp.tool()
    async def query(text: str, top_k: int | None = None) -> str:
        """
        Run a RAG query against the vector index and return the answer.

        Parameters
        ----------
        text:
            The question/query string.
        top_k:
            Optional number of chunks to retrieve.
        """
        pipeline = await get_pipeline()
        res = await pipeline.query(text, top_k=top_k)
        return f"Answer: {res.answer}\nQuery ID: {res.query_id}"

    @mcp.tool()
    async def replay(query_id: str) -> str:
        """
        Replay a past query execution against its original index snapshot.

        Parameters
        ----------
        query_id:
            UUID of the query to replay.
        """
        pipeline = await get_pipeline()
        from rag_timetravel.replay.engine import ReplayEngine

        engine = ReplayEngine(pipeline)
        res = await engine.replay(query_id)
        return (
            f"Replayed Answer: {res.answer}\n"
            f"Snapshot ID: {res.snapshot_id}\n"
            f"LanceDB Version: {res.lancedb_version}"
        )

    @mcp.tool()
    async def diff(left_query_id: str, right_query_id: str) -> str:
        """
        Compare two query executions (retrieval diff and semantic answer difference).

        Parameters
        ----------
        left_query_id:
            Query ID of the 'before' state.
        right_query_id:
            Query ID of the 'after' state.
        """
        pipeline = await get_pipeline()
        from rag_timetravel.diff.comparator import Comparator

        comp = Comparator(pipeline)
        res = await comp.compare(left_query_id, right_query_id)
        return res.to_text()

    @mcp.tool()
    async def take_snapshot(label: str | None = None) -> str:
        """
        Take a snapshot of the current vector index version.

        Parameters
        ----------
        label:
            Optional friendly label/name for the snapshot.
        """
        pipeline = await get_pipeline()
        res = await pipeline.take_snapshot(label)
        return (
            f"Snapshot taken successfully.\n"
            f"ID: {res['snapshot_id']}\n"
            f"LanceDB Version: {res['lancedb_version']}"
        )

    @mcp.tool()
    async def bisect(
        query_text: str,
        contains: str | None = None,
        not_contains: str | None = None,
        top_k: int | None = None,
    ) -> str:
        """
        Binary search snapshots to find when an answer changed.
        Provide either 'contains' or 'not_contains'.

        Parameters
        ----------
        query_text:
            The question/query to run against snapshots.
        contains:
            Substring that must be present in the answer.
        not_contains:
            Substring that must not be present in the answer.
        top_k:
            Optional number of chunks to retrieve.
        """
        if not contains and not not_contains:
            return "Error: Provide contains or not_contains parameter."
        if contains and not_contains:
            return "Error: Provide only one of contains or not_contains."

        if contains:
            keyword = contains.lower()
            predicate = lambda answer: keyword in answer.lower()  # noqa: E731
            desc = f"contains {contains!r}"
        elif not_contains:
            keyword = not_contains.lower()
            predicate = lambda answer: keyword not in answer.lower()  # noqa: E731
            desc = f"does not contain {not_contains!r}"
        else:
            return "Error: Provide contains or not_contains parameter."

        pipeline = await get_pipeline()
        from rag_timetravel.bisect.engine import BisectEngine

        engine = BisectEngine(pipeline)
        res = await engine.bisect(query_text, predicate, top_k=top_k)

        if not res.found:
            return f"No transition found. Predicate '{desc}' was identical across all snapshots."
        return (
            f"Transition found!\n"
            f"Last GOOD snapshot: {res.good_snapshot_id}\n"
            f"First BAD snapshot: {res.bad_snapshot_id}\n"
            f"Checked {res.snapshots_checked} snapshots."
        )

    return mcp
