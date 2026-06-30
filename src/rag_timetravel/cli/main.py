"""
rag_timetravel.cli.main
~~~~~~~~~~~~~~~~~~~~~~~~

Command-line interface for rag-timetravel.

Commands
--------
    rag-timetravel ingest     <file_or_dir>       Ingest documents
    rag-timetravel snapshot   [--label TEXT]      Take an index snapshot
    rag-timetravel query      <text>              Run a query
    rag-timetravel replay     --query-id UUID     Replay a past query
    rag-timetravel replay     --text TEXT         Replay at a timestamp
                              --as-of DATETIME
    rag-timetravel diff       --left UUID         Diff two queries
                              --right UUID
    rag-timetravel trace      --query-id UUID     Show event trace
    rag-timetravel snapshots                      List snapshots
    rag-timetravel bisect     --text TEXT         Binary-search snapshots
                              --contains KEYWORD
    rag-timetravel serve      [--port INT]        Start the API server
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="rag-timetravel",
    help="Event-sourced RAG pipeline with time-travel debugging.",
    add_completion=False,
)
console = Console()

# Default project path (can be overridden with --project on every command)
DEFAULT_PROJECT = "./rag_project"


def _run(coro):
    """Run an async function from a sync CLI entry point."""
    return asyncio.run(coro)


@asynccontextmanager
async def _open_pipeline(project: str, config=None):
    """Open a pipeline and guarantee it is closed when the command finishes.

    If ``RAG_TIMETRAVEL_INDEX_URI`` is set (e.g. ``s3://bucket/index``) the
    LanceDB index is opened from that object store while the event log stays
    local under ``project``. Credentials are read from the environment.
    """
    import os

    from rag_timetravel.core.config import PipelineConfig
    from rag_timetravel.core.pipeline import RAGPipeline

    pipeline = await RAGPipeline.create(
        project,
        config or PipelineConfig(),
        index_uri=os.environ.get("RAG_TIMETRAVEL_INDEX_URI") or None,
    )
    try:
        yield pipeline
    finally:
        await pipeline.aclose()


# ── ingest ─────────────────────────────────────────────────────────────────────


@app.command()
def ingest(
    path: str = typer.Argument(..., help="File or directory to ingest"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p", help="Project directory"),
    recursive: bool = typer.Option(False, "--recursive", "-r", help="Recurse into directories"),
):
    """Ingest a file or directory of text documents."""

    async def _ingest():
        from rag_timetravel.cli.ingest_utils import collect_text_files

        p = Path(path)
        files = collect_text_files(p, recursive=recursive)
        if not p.is_file() and not p.is_dir():
            console.print(f"[red]Path not found: {path}[/red]")
            raise typer.Exit(1)

        if not files:
            console.print(f"[yellow]No .txt or .md files found under {path}[/yellow]")
            return

        async with _open_pipeline(project) as pipeline:
            for f in files:
                text = f.read_text(encoding="utf-8", errors="ignore")
                doc_id = await pipeline.ingest(source=str(f), text=text)
                console.print(f"[green]✓[/green] {f.name} → {doc_id[:8]}...")

        console.print(f"\n[bold]Ingested {len(files)} file(s) into {project}[/bold]")

    _run(_ingest())


# ── snapshot ───────────────────────────────────────────────────────────────────


@app.command()
def snapshot(
    label: str | None = typer.Option(None, "--label", "-l", help="Human-readable label"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
):
    """Take a manual index snapshot."""

    async def _snap():
        async with _open_pipeline(project) as pipeline:
            snap = await pipeline.take_snapshot(label=label)
        console.print("[green]Snapshot taken[/green]")
        console.print(f"  ID:              {snap['snapshot_id']}")
        console.print(f"  LanceDB version: {snap['lancedb_version']}")
        console.print(f"  Vectors:         {snap['vector_count']}")
        if label:
            console.print(f"  Label:           {label}")

    _run(_snap())


# ── query ──────────────────────────────────────────────────────────────────────


@app.command()
def query(
    text: str = typer.Argument(..., help="Query text"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    top_k: int | None = typer.Option(None, "--top-k", "-k", help="Chunks to retrieve"),
    show_chunks: bool = typer.Option(False, "--chunks", "-c", help="Show retrieved chunks"),
    mode: str | None = typer.Option(
        None, "--mode", "-m", help="Retrieval mode: vector | bm25 | hybrid"
    ),
    reranker: str | None = typer.Option(
        None, "--reranker", help="Reranker name (e.g. none, lexical-overlap-v1)"
    ),
    alpha: float | None = typer.Option(
        None, "--alpha", help="Hybrid fusion weight in [0,1] (1=vector, 0=bm25)"
    ),
):
    """Run a RAG query and print the answer."""

    async def _query():
        from rag_timetravel.core.config import PipelineConfig

        cfg = PipelineConfig()
        if mode is not None:
            cfg.retrieval_mode = mode
        if reranker is not None:
            cfg.reranker = reranker
        if alpha is not None:
            cfg.hybrid_alpha = alpha

        async with _open_pipeline(project, cfg) as pipeline:
            result = await pipeline.query(text, top_k=top_k)

        console.print("\n[bold cyan]Answer[/bold cyan]")
        console.print(result.answer)
        console.print(f"\n[dim]query_id: {result.query_id}[/dim]")
        console.print(f"[dim]latency:  {result.total_latency_ms:.0f} ms[/dim]")

        if show_chunks:
            console.print("\n[bold]Retrieved chunks[/bold]")
            for i, chunk in enumerate(result.chunks, 1):
                console.print(f"\n[cyan][{i}][/cyan] {chunk.source} (score={chunk.score:.4f})")
                console.print(chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""))

    _run(_query())


# ── replay ─────────────────────────────────────────────────────────────────────


@app.command()
def replay(
    query_id: str | None = typer.Option(None, "--query-id", "-q", help="query_id to replay"),
    text: str | None = typer.Option(None, "--text", "-t", help="Text to replay as-of"),
    as_of: str | None = typer.Option(None, "--as-of", help="ISO datetime for as-of replay"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
):
    """Replay a past query against its original index snapshot."""

    async def _replay():
        from rag_timetravel.replay.engine import ReplayEngine

        if not query_id and not (text and as_of):
            console.print("[red]Provide --query-id OR (--text AND --as-of)[/red]")
            raise typer.Exit(1)

        async with _open_pipeline(project) as pipeline:
            engine = ReplayEngine(pipeline)
            if query_id:
                try:
                    result = await engine.replay(query_id)
                except ValueError as e:
                    console.print(f"[red]{e}[/red]")
                    raise typer.Exit(1)
                console.print("\n[bold cyan]Replay Answer[/bold cyan]")
                console.print(result.answer)
                console.print(f"\n[dim]replay_id:       {result.replay_id}[/dim]")
                console.print(f"[dim]original_query:  {result.original_query_id}[/dim]")
                console.print(f"[dim]snapshot_id:     {result.snapshot_id}[/dim]")
                console.print(f"[dim]lancedb_version: {result.lancedb_version}[/dim]")
                console.print(f"[dim]latency:         {result.latency_ms:.0f} ms[/dim]")
            else:
                import datetime

                ts = datetime.datetime.fromisoformat(as_of).timestamp()
                result = await engine.replay_as_of(text=text, as_of=ts)
                console.print(f"\n[bold cyan]Replay Answer (as of {as_of})[/bold cyan]")
                console.print(result.answer)

    _run(_replay())


# ── diff ───────────────────────────────────────────────────────────────────────


@app.command()
def diff(
    left: str = typer.Option(..., "--left", "-l", help="Left (before) query_id or replay_id"),
    right: str = typer.Option(..., "--right", "-r", help="Right (after) query_id or replay_id"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    html: str | None = typer.Option(None, "--html", help="Write an HTML report to this path"),
):
    """Diff two query executions."""

    async def _diff():
        from rag_timetravel.diff.comparator import Comparator

        async with _open_pipeline(project) as pipeline:
            cmp = Comparator(pipeline)
            report = await cmp.compare(left, right)

        console.print(report.to_text())
        if html:
            from rag_timetravel.diff.report import render_html

            Path(html).write_text(render_html(report), encoding="utf-8")
            console.print(f"\n[green]HTML report written to {html}[/green]")

    _run(_diff())


# ── trace ──────────────────────────────────────────────────────────────────────


@app.command()
def trace(
    query_id: str = typer.Option(..., "--query-id", "-q"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
):
    """Print the full event trace for a query."""

    async def _trace():
        import datetime

        async with _open_pipeline(project) as pipeline:
            events = await pipeline.get_event_trace(query_id)

        if not events:
            console.print(f"[red]No events found for query_id={query_id!r}[/red]")
            raise typer.Exit(1)

        table = Table(title=f"Event trace: {query_id[:8]}...")
        table.add_column("Time", style="dim")
        table.add_column("Type", style="cyan")
        table.add_column("Key payload", style="white")

        for e in events:
            ts = datetime.datetime.fromtimestamp(e["timestamp"]).strftime("%H:%M:%S.%f")[:-3]
            table.add_row(ts, e["event_type"], _preview_payload(e["payload"]))

        console.print(table)

    _run(_trace())


# ── snapshots ──────────────────────────────────────────────────────────────────


@app.command(name="snapshots")
def list_snapshots(
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
):
    """List all index snapshots."""

    async def _list():
        import datetime

        async with _open_pipeline(project) as pipeline:
            snaps = await pipeline.store.list_snapshots()

        if not snaps:
            console.print("[dim]No snapshots yet. Run `rag-timetravel snapshot`.[/dim]")
            return

        table = Table(title="Index Snapshots")
        table.add_column("ID", style="dim")
        table.add_column("Time", style="cyan")
        table.add_column("LanceDB ver", justify="right")
        table.add_column("Vectors", justify="right")
        table.add_column("Label", style="green")

        for s in snaps:
            ts = datetime.datetime.fromtimestamp(s["timestamp"]).strftime("%Y-%m-%d %H:%M")
            table.add_row(
                s["snapshot_id"][:8] + "...",
                ts,
                str(s["lancedb_version"]),
                str(s["vector_count"]),
                s.get("label") or "",
            )

        console.print(table)

    _run(_list())


# ── bisect ────────────────────────────────────────────────────────────────────


@app.command()
def bisect(
    text: str = typer.Option(..., "--text", "-t", help="Query text to bisect"),
    contains: str | None = typer.Option(
        None, "--contains", help="Predicate: answer must contain this substring (case-insensitive)"
    ),
    not_contains: str | None = typer.Option(
        None, "--not-contains", help="Predicate: answer must NOT contain this substring"
    ),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    top_k: int | None = typer.Option(None, "--top-k", "-k"),
    show_steps: bool = typer.Option(False, "--steps", help="Print each bisect step"),
):
    """Binary-search snapshots to find when a query answer changed.

    Provide exactly one of --contains or --not-contains as the predicate.
    The bisect finds the first snapshot where the predicate flips.
    """

    async def _bisect():
        from rag_timetravel.bisect.engine import BisectEngine

        if not contains and not not_contains:
            console.print("[red]Provide --contains or --not-contains as the predicate.[/red]")
            raise typer.Exit(1)
        if contains and not_contains:
            console.print("[red]Provide only one of --contains or --not-contains.[/red]")
            raise typer.Exit(1)

        if contains:
            keyword = contains.lower()
            predicate = lambda answer: keyword in answer.lower()  # noqa: E731
            predicate_desc = f"answer contains {contains!r}"
        else:
            keyword = not_contains.lower()
            predicate = lambda answer: keyword not in answer.lower()  # noqa: E731
            predicate_desc = f"answer does NOT contain {not_contains!r}"

        console.print(f"[bold]Bisecting:[/bold] {text!r}")
        console.print(f"[bold]Predicate:[/bold] {predicate_desc}")
        console.print("")

        async with _open_pipeline(project) as pipeline:
            engine = BisectEngine(pipeline)
            result = await engine.bisect(text, predicate, top_k=top_k)

        if show_steps:
            for i, step in enumerate(result.steps, 1):
                icon = "[green]GOOD[/green]" if step.predicate_result else "[red]BAD[/red]"
                console.print(
                    f"  Step {i}: {step.snapshot_id[:8]}... v{step.lancedb_version} {icon}"
                )
            console.print("")

        if not result.found:
            console.print(
                "[yellow]No transition found: predicate was the same across all snapshots.[/yellow]"
            )
            console.print(f"[dim]Snapshots checked: {result.snapshots_checked}[/dim]")
            return

        console.print("[bold green]Transition found![/bold green]")
        console.print(f"  Last GOOD snapshot: [green]{result.good_snapshot_id}[/green]")
        console.print(f"  First BAD snapshot: [red]{result.bad_snapshot_id}[/red]")
        console.print(f"  Snapshots checked:  {result.snapshots_checked}")

    _run(_bisect())


# ── serve ──────────────────────────────────────────────────────────────────────


@app.command()
def serve(
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    port: int = typer.Option(8000, "--port"),
    host: str = typer.Option("127.0.0.1", "--host"),
):
    """Start the FastAPI server."""
    import uvicorn

    from rag_timetravel.api.server import create_app_for_project
    from rag_timetravel.core.config import PipelineConfig

    # The app opens its pipeline inside uvicorn's event loop via lifespan, so
    # the async DB connections live on the loop that actually serves requests.
    app_obj = create_app_for_project(project, PipelineConfig())

    console.print(f"[green]rag-timetravel API running at http://{host}:{port}[/green]")
    console.print(f"[dim]Project: {project}[/dim]")
    console.print(f"[dim]Docs:    http://{host}:{port}/docs[/dim]")

    uvicorn.run(app_obj, host=host, port=port, log_level="warning")


# ── mcp ────────────────────────────────────────────────────────────────────────


@app.command()
def mcp(
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
):
    """Start the MCP server using FastMCP."""
    from rag_timetravel.mcp.server import create_mcp_server

    console.print("[green]Starting rag-timetravel MCP server...[/green]")
    console.print(f"[dim]Project: {project}[/dim]")

    try:
        mcp_server = create_mcp_server(project)
    except ImportError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    mcp_server.run()


# ── regression test subcommands ────────────────────────────────────────────────

test_app = typer.Typer(help="Golden query regression testing")
app.add_typer(test_app, name="test")


@test_app.command("capture")
def test_capture(
    queries: list[str] = typer.Argument(..., help="Query texts to capture as golden baseline"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    suite: str | None = typer.Option(
        None, "--suite", help="Path to golden.json (default: project/golden.json)"
    ),
    top_k: int | None = typer.Option(None, "--top-k", "-k"),
):
    """Capture current retrieval results as a golden query suite."""

    async def _capture():
        from rag_timetravel.regression.runner import RegressionRunner

        suite_path = suite or str(Path(project) / "golden.json")
        async with _open_pipeline(project) as pipeline:
            runner = RegressionRunner(pipeline)
            golden = await runner.capture(queries, top_k=top_k)
            golden.save(suite_path)
        console.print(f"[green]Captured {len(queries)} golden query(s) to {suite_path}[/green]")

    _run(_capture())


@test_app.command("run")
def test_run(
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    suite: str | None = typer.Option(None, "--suite"),
    threshold: float = typer.Option(0.8, "--threshold", "-t"),
):
    """Run golden queries against the live index; exit non-zero on drift."""

    async def _run_suite():
        from rag_timetravel.regression.runner import RegressionRunner
        from rag_timetravel.regression.suite import GoldenSuite

        suite_path = suite or str(Path(project) / "golden.json")
        if not Path(suite_path).exists():
            console.print(f"[red]Suite not found: {suite_path}[/red]")
            raise typer.Exit(2)

        golden = GoldenSuite.load(suite_path)
        async with _open_pipeline(project) as pipeline:
            runner = RegressionRunner(pipeline)
            report = await runner.run(golden, threshold=threshold)

        console.print(report.to_text())
        raise typer.Exit(report.exit_code)

    _run(_run_suite())


# ── lineage ────────────────────────────────────────────────────────────────────


@app.command()
def lineage(
    left: str = typer.Option(..., "--left", "-l"),
    right: str = typer.Option(..., "--right", "-r"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
):
    """Explain why retrieval changed between two query runs."""

    async def _lineage():
        from rag_timetravel.lineage.tracer import LineageTracer

        async with _open_pipeline(project) as pipeline:
            tracer = LineageTracer(pipeline)
            report = await tracer.explain(left, right)
        console.print(report.to_text())

    _run(_lineage())


@app.command(name="snapshot-diff")
def snapshot_diff(
    from_snap: str = typer.Option(..., "--from", help="Left snapshot id"),
    to_snap: str = typer.Option(..., "--to", help="Right snapshot id"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
):
    """Diff chunk sets between two snapshots."""

    async def _snap_diff():
        from rag_timetravel.lineage.tracer import LineageTracer

        async with _open_pipeline(project) as pipeline:
            store = pipeline.store
            snap_a = await store.get_snapshot(from_snap)
            snap_b = await store.get_snapshot(to_snap)
            if not snap_a or not snap_b:
                console.print("[red]Snapshot not found[/red]")
                raise typer.Exit(2)
            tracer = LineageTracer(pipeline)
            diff = await tracer.diff_snapshots(
                snap_a["lancedb_version"],
                snap_b["lancedb_version"],
            )
        d = diff.to_dict()
        console.print(
            f"[bold]Snapshot diff v{snap_a['lancedb_version']} -> "
            f"v{snap_b['lancedb_version']}[/bold]"
        )
        console.print(f"  Chunks added:     {len(d['chunks_added'])}")
        console.print(f"  Chunks removed:   {len(d['chunks_removed'])}")
        console.print(f"  Docs re-chunked:  {len(d['docs_rechunked'])}")
        console.print(f"  Chunks modified:  {len(d['chunks_modified'])}")

    _run(_snap_diff())


# ── drift ──────────────────────────────────────────────────────────────────────


@app.command()
def drift(
    from_snap: str = typer.Option(..., "--from"),
    to_snap: str = typer.Option(..., "--to"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    source: str | None = typer.Option(None, "--source", "-s"),
    threshold: float = typer.Option(0.9, "--threshold", "-t"),
):
    """Detect embedding drift between two snapshots."""

    async def _drift():
        from rag_timetravel.drift.detector import EmbeddingDriftDetector

        async with _open_pipeline(project) as pipeline:
            store = pipeline.store
            snap_a = await store.get_snapshot(from_snap)
            snap_b = await store.get_snapshot(to_snap)
            if not snap_a or not snap_b:
                console.print("[red]Snapshot not found[/red]")
                raise typer.Exit(2)
            detector = EmbeddingDriftDetector(pipeline)
            va = snap_a["lancedb_version"]
            vb = snap_b["lancedb_version"]
            if source:
                sd = await detector.drift_for_source(source, va, vb, snap_a, snap_b)
                console.print(str(sd.to_dict()))
            else:
                report = await detector.scan(va, vb, threshold, snap_a, snap_b)
                if report.embedder_note:
                    console.print(f"[yellow]{report.embedder_note}[/yellow]")
                for sd in report.sources:
                    cos = sd.centroid_cosine
                    cos_str = f"{cos:.3f}" if cos is not None else "n/a"
                    console.print(
                        f"  {sd.source}: centroid_cosine={cos_str} {sd.incomparable_reason}"
                    )

    _run(_drift())


# ── prune ──────────────────────────────────────────────────────────────────────


def _parse_duration(value: str) -> float:
    """Parse duration like 30d, 24h, 3600s into seconds."""
    value = value.strip().lower()
    if value.endswith("d"):
        return float(value[:-1]) * 86400
    if value.endswith("h"):
        return float(value[:-1]) * 3600
    if value.endswith("s"):
        return float(value[:-1])
    return float(value)


@app.command()
def prune(
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    max_snapshots: int | None = typer.Option(None, "--max-snapshots"),
    max_age: str | None = typer.Option(None, "--max-age", help="e.g. 30d, 24h, 3600s"),
    dry_run: bool = typer.Option(False, "--dry-run"),
):
    """Apply event-log retention (opt-in admin operation)."""

    async def _prune():
        from rag_timetravel.core.retention import RetentionPolicy, apply_retention

        age_seconds = _parse_duration(max_age) if max_age else None
        policy = RetentionPolicy(
            max_snapshots=max_snapshots or 50,
            max_event_age_seconds=age_seconds,
        )
        async with _open_pipeline(project) as pipeline:
            before_count = await pipeline.store.count()
            result = await apply_retention(pipeline.store, policy, dry_run=dry_run)
            after_count = await pipeline.store.count() if not dry_run else before_count

        mode = "dry-run" if dry_run else "applied"
        console.print(f"[bold]Retention {mode}[/bold]")
        console.print(f"  Events before: {before_count}")
        console.print(f"  Events after:  {after_count}")
        console.print(result.to_dict())

    _run(_prune())


# ── compare-configs ────────────────────────────────────────────────────────────


@app.command(name="compare-configs")
def compare_configs_cmd(
    corpus: str = typer.Option(..., "--corpus"),
    config_a: str = typer.Option(..., "--config-a", help="Path to config A JSON"),
    config_b: str = typer.Option(..., "--config-b", help="Path to config B JSON"),
    query: list[str] = typer.Option(..., "--query", "-q"),
):
    """Compare two pipeline configs over the same corpus."""

    async def _compare():
        from rag_timetravel.compare.config_compare import compare_configs
        from rag_timetravel.core.config import PipelineConfig

        cfg_a = PipelineConfig.from_json(Path(config_a).read_text(encoding="utf-8"))
        cfg_b = PipelineConfig.from_json(Path(config_b).read_text(encoding="utf-8"))
        report = await compare_configs(corpus, cfg_a, cfg_b, list(query))
        console.print(report.to_text())

    _run(_compare())


# ── export-traces ────────────────────────────────────────────────────────────


@app.command(name="export-traces")
def export_traces(
    query_id: str = typer.Option(..., "--query-id", "-q", help="query_id or replay_id"),
    project: str = typer.Option(DEFAULT_PROJECT, "--project", "-p"),
    out: str | None = typer.Option(
        None, "--out", "-o", help="Write OTLP/JSON here (default: stdout)"
    ),
    otel: bool = typer.Option(
        False, "--otel", help="Emit live spans via the OpenTelemetry SDK ([otel] extra)"
    ),
):
    """Export a query's event-log trace as OpenTelemetry (OTLP/JSON) spans.

    The OTLP payload can be POSTed to any OTLP/HTTP collector (Phoenix,
    Langfuse, Jaeger, Tempo, ...). With --otel, spans are emitted through a
    configured OpenTelemetry SDK instead.
    """

    async def _export():
        import json

        from rag_timetravel.observability.exporter import TraceExporter

        async with _open_pipeline(project) as pipeline:
            exporter = TraceExporter(pipeline)
            spans = await exporter.spans_for(query_id)
            if not spans:
                console.print(f"[red]No events found for {query_id!r}[/red]")
                raise typer.Exit(1)

            if otel:
                try:
                    count = await exporter.export_otel(query_id)
                except ImportError as e:
                    console.print(f"[red]{e}[/red]")
                    raise typer.Exit(1)
                console.print(f"[green]Emitted {count} span(s) via OpenTelemetry[/green]")
                return

            payload = await exporter.to_otlp(query_id)

        text = json.dumps(payload, indent=2)
        if out:
            Path(out).write_text(text, encoding="utf-8")
            console.print(f"[green]Wrote OTLP trace ({len(spans)} spans) to {out}[/green]")
        else:
            console.print(text)

    _run(_export())


# ── helpers ────────────────────────────────────────────────────────────────────


def _preview_payload(payload: dict) -> str:
    """One-line summary of the most interesting fields in an event payload."""
    if "answer" in payload:
        return f"answer: {payload['answer'][:60]}..."
    if "text" in payload:
        return f"text: {payload['text'][:60]}"
    if "chunk_ids" in payload:
        return f"{len(payload['chunk_ids'])} chunks, latency={payload.get('latency_ms', 0):.0f}ms"
    if "lancedb_version" in payload:
        return f"version={payload['lancedb_version']}, vectors={payload.get('vector_count', '?')}"
    if "source" in payload:
        return f"source={payload['source']}, chunks={payload.get('chunk_count', '?')}"
    return str(payload)[:80]


if __name__ == "__main__":
    app()
