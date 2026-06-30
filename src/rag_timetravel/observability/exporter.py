"""
rag_timetravel.observability.exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

High-level trace export from a live pipeline's event log.

``TraceExporter`` loads a query's (or replay's) events and turns them into
spans (see ``observability.spans``). Two output paths:

* ``to_otlp(query_id)`` - a plain OTLP/JSON dict you can store, inspect, or
  POST to any OTLP/HTTP ``/v1/traces`` collector. Works with no extra deps and
  covers Phoenix, Langfuse, Jaeger, Tempo, Honeycomb, etc.
* ``export_otel(query_id)`` - emit live spans through the OpenTelemetry SDK if
  it is installed and a tracer provider is configured. Optional ``[otel]``
  extra; raises a clear ImportError otherwise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rag_timetravel.observability.spans import SpanData, build_spans, to_otlp

if TYPE_CHECKING:
    from rag_timetravel.core.pipeline import RAGPipeline


class TraceExporter:
    """Export event-log traces for a pipeline as OpenTelemetry spans."""

    def __init__(self, pipeline: RAGPipeline, service_name: str = "rag-timetravel") -> None:
        self._pipeline = pipeline
        self._store = pipeline.store
        self._service_name = service_name

    async def spans_for(self, query_id: str) -> list[SpanData]:
        """Build the span tree for ``query_id`` (a query_id or replay_id)."""
        events = await self._store.get_by_query_id(query_id)
        return build_spans(events)

    async def to_otlp(self, query_id: str) -> dict[str, Any]:
        """Return the OTLP/JSON request dict for ``query_id``'s trace."""
        spans = await self.spans_for(query_id)
        return to_otlp(spans, service_name=self._service_name)

    async def export_otel(self, query_id: str) -> int:
        """
        Emit the trace through the OpenTelemetry SDK.

        Returns the number of spans emitted. Requires the optional ``otel``
        extra (``opentelemetry-sdk``). Spans are created on the globally
        configured tracer provider, so configure your OTLP exporter / collector
        via the standard OpenTelemetry environment variables.
        """
        spans = await self.spans_for(query_id)
        return emit_to_otel(spans, service_name=self._service_name)


def emit_to_otel(spans: list[SpanData], service_name: str = "rag-timetravel") -> int:
    """
    Replay pre-built spans onto the active OpenTelemetry tracer.

    We set explicit ``start_time`` / ``end_time`` (nanoseconds) so the emitted
    spans keep their original historical timing rather than "now". Parent/child
    structure is preserved via a context per span.
    """
    try:
        from opentelemetry import trace
        from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags
    except ImportError as e:  # pragma: no cover - exercised only without otel
        raise ImportError(
            "export_otel requires the optional 'otel' extra. Install it with: "
            "pip install 'rag-timetravel[otel]' (or use to_otlp() for a "
            "dependency-free OTLP/JSON payload)."
        ) from e

    tracer = trace.get_tracer("rag_timetravel", service_name)
    by_id: dict[str, SpanData] = {s.span_id: s for s in spans}
    emitted = 0

    for span in spans:
        parent_ctx = None
        if span.parent_span_id and span.parent_span_id in by_id:
            parent = by_id[span.parent_span_id]
            parent_sc = SpanContext(
                trace_id=int(parent.trace_id, 16),
                span_id=int(parent.span_id, 16),
                is_remote=False,
                trace_flags=TraceFlags(TraceFlags.SAMPLED),
            )
            parent_ctx = trace.set_span_in_context(NonRecordingSpan(parent_sc))

        otel_span = tracer.start_span(
            span.name,
            context=parent_ctx,
            start_time=span.start_unix_nano,
            attributes=span.attributes,
        )
        otel_span.end(end_time=span.end_unix_nano)
        emitted += 1

    return emitted
