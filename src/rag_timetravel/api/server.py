"""
rag_timetravel.api.server
~~~~~~~~~~~~~~~~~~~~~~~~~~

FastAPI application exposing the full rag-timetravel API.

There are two ways to build the app:

``create_app(pipeline)``
    Wrap an already-initialised RAGPipeline. Useful for tests and for embedding
    the API inside a larger async application that owns the pipeline lifecycle.

``create_app_for_project(project, config=None)``
    Build an app that opens its own pipeline on startup and closes it on
    shutdown, via FastAPI's lifespan. This is what the CLI ``serve`` uses, and
    it is the correct pattern: the pipeline (and its async DB connections) is
    created inside the event loop that will actually serve requests.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.diff.comparator import Comparator
from rag_timetravel.diff.report import render_html
from rag_timetravel.replay.engine import ReplayEngine

# ── Request models ───────────────────────────────────────────────────────────


class IngestRequest(BaseModel):
    source: str
    text: str


class QueryRequest(BaseModel):
    text: str
    top_k: int | None = None


class ReplayRequest(BaseModel):
    query_id: str


class ReplayAsOfRequest(BaseModel):
    text: str
    as_of: float  # unix timestamp


class DiffRequest(BaseModel):
    left_query_id: str
    right_query_id: str


class SnapshotRequest(BaseModel):
    label: str | None = None


class BisectRequest(BaseModel):
    query_text: str
    contains: str | None = None
    not_contains: str | None = None
    top_k: int | None = None


class RegressionRunRequest(BaseModel):
    suite_path: str | None = None
    threshold: float = 0.8


class CompareConfigsRequest(BaseModel):
    corpus_path: str
    config_a_json: str
    config_b_json: str
    queries: list[str]


# ── App factories ────────────────────────────────────────────────────────────


def create_app(pipeline: RAGPipeline) -> FastAPI:
    """Build an app around an already-initialised pipeline (no lifecycle mgmt)."""
    app = FastAPI(
        title="rag-timetravel",
        description="Event-sourced RAG pipeline with time-travel debugging",
        version="0.1.0",
    )
    _attach(app, pipeline)
    _register_routes(app)
    return app


def create_app_for_project(project: str, config: PipelineConfig | None = None) -> FastAPI:
    """Build an app that opens/closes its own pipeline via lifespan."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pipeline = await RAGPipeline.create(project, config)
        _attach(app, pipeline)
        app.state.project_path = project
        try:
            yield
        finally:
            await pipeline.aclose()

    app = FastAPI(
        title="rag-timetravel",
        description="Event-sourced RAG pipeline with time-travel debugging",
        version="0.1.0",
        lifespan=lifespan,
    )
    _register_routes(app)
    return app


def _attach(app: FastAPI, pipeline: RAGPipeline) -> None:
    app.state.pipeline = pipeline
    app.state.replay_engine = ReplayEngine(pipeline)
    app.state.comparator = Comparator(pipeline)


# ── Routes ───────────────────────────────────────────────────────────────────


def _register_routes(app: FastAPI) -> None:
    # Handlers read app.state lazily so they work whether state was set eagerly
    # (create_app) or during the lifespan startup (create_app_for_project).

    @app.post("/ingest", summary="Ingest a document")
    async def ingest(req: IngestRequest) -> dict[str, Any]:
        doc_id = await app.state.pipeline.ingest(source=req.source, text=req.text)
        return {"doc_id": doc_id, "source": req.source}

    @app.post("/query", summary="Run a RAG query")
    async def query(req: QueryRequest) -> dict[str, Any]:
        result = await app.state.pipeline.query(req.text, top_k=req.top_k)
        return {
            "query_id": result.query_id,
            "answer": result.answer,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "text": (c.text[:200] + "...") if len(c.text) > 200 else c.text,
                    "score": c.score,
                }
                for c in result.chunks
            ],
            "total_latency_ms": result.total_latency_ms,
            "model": result.model,
        }

    @app.get("/query/{query_id}", summary="Get event trace for a query")
    async def get_query(query_id: str) -> dict[str, Any]:
        events = await app.state.pipeline.get_event_trace(query_id)
        if not events:
            raise HTTPException(status_code=404, detail=f"query_id {query_id!r} not found")
        return {"query_id": query_id, "events": events}

    @app.post("/replay", summary="Replay a past query against its original index state")
    async def replay(req: ReplayRequest) -> dict[str, Any]:
        try:
            result = await app.state.replay_engine.replay(req.query_id)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return {
            "replay_id": result.replay_id,
            "original_query_id": result.original_query_id,
            "query_text": result.query_text,
            "answer": result.answer,
            "snapshot_id": result.snapshot_id,
            "lancedb_version": result.lancedb_version,
            "chunks": [
                {"chunk_id": c.chunk_id, "source": c.source, "score": c.score}
                for c in result.chunks_retrieved
            ],
            "latency_ms": result.latency_ms,
        }

    @app.post("/replay/as-of", summary="Replay query text against a historical index state")
    async def replay_as_of(req: ReplayAsOfRequest) -> dict[str, Any]:
        result = await app.state.replay_engine.replay_as_of(text=req.text, as_of=req.as_of)
        return {
            "replay_id": result.replay_id,
            "query_text": result.query_text,
            "answer": result.answer,
            "snapshot_id": result.snapshot_id,
            "lancedb_version": result.lancedb_version,
            "latency_ms": result.latency_ms,
        }

    @app.post("/diff", summary="Diff two query executions")
    async def diff(req: DiffRequest) -> dict[str, Any]:
        report = await app.state.comparator.compare(req.left_query_id, req.right_query_id)
        return report.to_dict()

    @app.get(
        "/diff/{left}/{right}/html",
        summary="Rendered HTML diff report",
        response_class=HTMLResponse,
    )
    async def diff_html(left: str, right: str) -> HTMLResponse:
        report = await app.state.comparator.compare(left, right)
        return HTMLResponse(content=render_html(report))

    @app.get("/snapshots", summary="List all index snapshots")
    async def list_snapshots() -> dict[str, Any]:
        snapshots = await app.state.pipeline.store.list_snapshots()
        return {"snapshots": snapshots}

    @app.post("/snapshot", summary="Take a manual index snapshot")
    async def take_snapshot(req: SnapshotRequest) -> dict[str, Any]:
        return await app.state.pipeline.take_snapshot(label=req.label)

    @app.get("/events", summary="Query the raw event log")
    async def list_events(
        query_id: str | None = None,
        event_type: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        store = app.state.pipeline.store
        if query_id:
            events = await store.get_by_query_id(query_id)
            return {"events": [e.to_dict() for e in events], "count": len(events)}

        if event_type:
            from rag_timetravel.core.events import EventType as ET

            try:
                et = ET(event_type)
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Unknown event_type: {event_type!r}")
            events = await store.get_by_type(et, since=since, until=until, limit=limit)
        else:
            events = await store.get_range(since=since, until=until, limit=limit)

        return {"events": [e.to_dict() for e in events], "count": len(events)}

    @app.get("/health", summary="Health check")
    async def health() -> dict[str, str]:
        event_count = await app.state.pipeline.store.count()
        return {
            "status": "ok",
            "event_count": str(event_count),
            "model": app.state.pipeline.config.model,
        }

    @app.post("/bisect", summary="Binary search snapshots to locate when an answer changed")
    async def bisect(req: BisectRequest) -> dict[str, Any]:
        if not req.contains and not req.not_contains:
            raise HTTPException(
                status_code=400, detail="Provide contains or not_contains as the predicate."
            )
        if req.contains and req.not_contains:
            raise HTTPException(
                status_code=400, detail="Provide only one of contains or not_contains."
            )

        if req.contains:
            keyword = req.contains.lower()
            predicate = lambda answer: keyword in answer.lower()  # noqa: E731
        elif req.not_contains:
            keyword = req.not_contains.lower()
            predicate = lambda answer: keyword not in answer.lower()  # noqa: E731
        else:
            raise HTTPException(
                status_code=400, detail="Provide contains or not_contains as the predicate."
            )

        from rag_timetravel.bisect.engine import BisectEngine

        engine = BisectEngine(app.state.pipeline)
        result = await engine.bisect(req.query_text, predicate, top_k=req.top_k)

        return {
            "query_text": result.query_text,
            "found": result.found,
            "pivot_snapshot_id": result.pivot_snapshot_id,
            "good_snapshot_id": result.good_snapshot_id,
            "bad_snapshot_id": result.bad_snapshot_id,
            "snapshots_checked": result.snapshots_checked,
            "steps": [
                {
                    "snapshot_id": s.snapshot_id,
                    "lancedb_version": s.lancedb_version,
                    "answer": s.answer,
                    "predicate_result": s.predicate_result,
                }
                for s in result.steps
            ],
        }

    @app.post("/regression/run", summary="Run golden query regression suite")
    async def regression_run(req: RegressionRunRequest) -> dict[str, Any]:
        from rag_timetravel.regression.runner import RegressionRunner
        from rag_timetravel.regression.suite import GoldenSuite

        suite_path = req.suite_path
        if suite_path is None:
            import os

            base = getattr(app.state, "project_path", None) or "."
            suite_path = os.path.join(base, "golden.json")
        try:
            golden = GoldenSuite.load(suite_path)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Suite not found: {suite_path}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        runner = RegressionRunner(app.state.pipeline)
        report = await runner.run(golden, threshold=req.threshold)
        return report.to_dict()

    @app.get("/lineage/{left}/{right}", summary="Lineage trace between two queries")
    async def get_lineage(left: str, right: str) -> dict[str, Any]:
        from rag_timetravel.lineage.tracer import LineageTracer

        tracer = LineageTracer(app.state.pipeline)
        try:
            report = await tracer.explain(left, right)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return report.to_dict()

    @app.get("/snapshots/{snap_a}/{snap_b}/diff", summary="Diff two snapshots")
    async def snapshots_diff(snap_a: str, snap_b: str) -> dict[str, Any]:
        from rag_timetravel.lineage.tracer import LineageTracer

        store = app.state.pipeline.store
        left = await store.get_snapshot(snap_a)
        right = await store.get_snapshot(snap_b)
        if not left or not right:
            raise HTTPException(status_code=404, detail="Snapshot not found")
        tracer = LineageTracer(app.state.pipeline)
        diff = await tracer.diff_snapshots(
            left["lancedb_version"],
            right["lancedb_version"],
        )
        return {
            "snapshot_a": snap_a,
            "snapshot_b": snap_b,
            "version_a": left["lancedb_version"],
            "version_b": right["lancedb_version"],
            **diff.to_dict(),
        }

    @app.get("/drift/{snap_a}/{snap_b}", summary="Embedding drift between snapshots")
    async def get_drift(
        snap_a: str,
        snap_b: str,
        threshold: float = 0.9,
        source: str | None = None,
    ) -> dict[str, Any]:
        from rag_timetravel.drift.detector import EmbeddingDriftDetector

        store = app.state.pipeline.store
        left = await store.get_snapshot(snap_a)
        right = await store.get_snapshot(snap_b)
        if not left or not right:
            raise HTTPException(status_code=404, detail="Snapshot not found")
        detector = EmbeddingDriftDetector(app.state.pipeline)
        va = left["lancedb_version"]
        vb = right["lancedb_version"]
        if source:
            sd = await detector.drift_for_source(source, va, vb, left, right)
            return sd.to_dict()
        report = await detector.scan(va, vb, threshold, left, right)
        return report.to_dict()

    @app.post("/compare-configs", summary="Compare two pipeline configs")
    async def post_compare_configs(req: CompareConfigsRequest) -> dict[str, Any]:
        from rag_timetravel.compare.config_compare import compare_configs
        from rag_timetravel.core.config import PipelineConfig

        cfg_a = PipelineConfig.from_json(req.config_a_json)
        cfg_b = PipelineConfig.from_json(req.config_b_json)
        try:
            report = await compare_configs(
                req.corpus_path,
                cfg_a,
                cfg_b,
                req.queries,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return report.to_dict()

    @app.get("/traces/{query_id}/otlp", summary="Export a query trace as OTLP/JSON")
    async def export_trace_otlp(query_id: str) -> dict[str, Any]:
        from rag_timetravel.observability.exporter import TraceExporter

        exporter = TraceExporter(app.state.pipeline)
        spans = await exporter.spans_for(query_id)
        if not spans:
            raise HTTPException(status_code=404, detail=f"query_id {query_id!r} not found")
        return await exporter.to_otlp(query_id)

    @app.get("/", summary="Web UI Dashboard", response_class=HTMLResponse)
    @app.get("/ui", summary="Web UI Dashboard", response_class=HTMLResponse)
    async def ui() -> HTMLResponse:
        from rag_timetravel.api.ui_html import UI_HTML

        return HTMLResponse(content=UI_HTML)
