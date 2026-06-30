"""Observability: export event-log traces as OpenTelemetry / OTLP spans."""

from rag_timetravel.observability.exporter import TraceExporter, emit_to_otel
from rag_timetravel.observability.spans import SpanData, build_spans, to_otlp

__all__ = [
    "TraceExporter",
    "emit_to_otel",
    "SpanData",
    "build_spans",
    "to_otlp",
]
