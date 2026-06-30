"""
rag_timetravel.observability.spans
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Turn a query's event log into OpenTelemetry spans.

rag-timetravel already records a precise, timestamped trace of every query
(QueryReceived -> RetrievalExecuted -> ContextAssembled -> GenerationExecuted
-> QueryCompleted). That is *exactly* a distributed trace, just stored in the
event log instead of a tracing backend. This module reshapes those events into
OTLP-compatible spans so they can be shipped to any OpenTelemetry collector:
Phoenix, Langfuse, Jaeger, Honeycomb, Grafana Tempo, etc.

The conversion is pure and offline: no SDK, no network. ``to_otlp()`` returns a
plain dict matching the OTLP/JSON ``ExportTraceServiceRequest`` schema, which
you can POST straight to an OTLP/HTTP ``/v1/traces`` endpoint. A live exporter
(``observability.exporter``) wraps this for the OpenTelemetry SDK when it is
installed.

Span shape
----------
* one root span ``rag.query`` spanning first -> last event;
* child spans for the retrieval and generation phases, with durations taken
  from the ``latency_ms`` recorded on those events (falling back to event
  spacing). Replay event types map to the same span names so replays and
  originals look identical in a tracing UI.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from rag_timetravel.core.events import Event, EventType

# OTLP SpanKind.INTERNAL
_KIND_INTERNAL = 1


def _hex_id(seed: str, nbytes: int) -> str:
    """Deterministic hex id of ``nbytes`` bytes derived from ``seed``."""
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()
    return digest[: nbytes * 2]


def _to_nanos(ts: float) -> int:
    return int(ts * 1_000_000_000)


@dataclass
class SpanData:
    """A single span, backend-agnostic."""

    name: str
    trace_id: str  # 32 hex chars (16 bytes)
    span_id: str  # 16 hex chars (8 bytes)
    start_unix_nano: int
    end_unix_nano: int
    parent_span_id: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def duration_ms(self) -> float:
        return (self.end_unix_nano - self.start_unix_nano) / 1_000_000


# Event types that open a "retrieval" / "generation" child span, and the span
# name they map to. Replay variants reuse the same names.
_RETRIEVAL_TYPES = {
    EventType.RETRIEVAL_EXECUTED: "rag.retrieval",
    EventType.REPLAY_RETRIEVAL_EXECUTED: "rag.retrieval",
}
_GENERATION_TYPES = {
    EventType.GENERATION_EXECUTED: "rag.generation",
    EventType.REPLAY_GENERATION_EXECUTED: "rag.generation",
}


def build_spans(events: list[Event]) -> list[SpanData]:
    """
    Build a span tree for one query (or replay) from its events.

    Returns an empty list if ``events`` is empty. The first event's ``query_id``
    seeds the trace id, so all spans for a query share a trace.
    """
    if not events:
        return []

    ordered = sorted(events, key=lambda e: e.timestamp)
    query_key = ordered[0].query_id or ordered[0].event_id
    trace_id = _hex_id(f"trace:{query_key}", 16)
    root_span_id = _hex_id(f"span:{query_key}:root", 8)

    start_ts = ordered[0].timestamp
    end_ts = ordered[-1].timestamp

    # Root span attributes are gathered from across the event set.
    root_attrs: dict[str, Any] = {"rag.query_id": query_key}
    spans: list[SpanData] = []

    for e in ordered:
        attrs = _phase_attributes(e)
        if e.event_type == EventType.QUERY_RECEIVED:
            if "text" in e.payload:
                root_attrs["rag.query.text"] = e.payload["text"]
            if "pipeline_config_id" in e.payload:
                root_attrs["rag.pipeline_config_id"] = e.payload["pipeline_config_id"]
        elif e.event_type == EventType.REPLAY_STARTED:
            root_attrs["rag.replay"] = True
            for key in ("text", "original_query_id", "snapshot_id", "lancedb_version"):
                if key in e.payload:
                    root_attrs[f"rag.{key}"] = e.payload[key]

        name = _RETRIEVAL_TYPES.get(e.event_type) or _GENERATION_TYPES.get(e.event_type)
        if name is None:
            continue

        latency_ms = float(e.payload.get("latency_ms", 0.0) or 0.0)
        child_end = e.timestamp
        child_start = e.timestamp - latency_ms / 1000.0
        if child_start < start_ts:
            child_start = start_ts
        spans.append(
            SpanData(
                name=name,
                trace_id=trace_id,
                span_id=_hex_id(f"span:{e.event_id}", 8),
                parent_span_id=root_span_id,
                start_unix_nano=_to_nanos(child_start),
                end_unix_nano=_to_nanos(child_end),
                attributes=attrs,
            )
        )

    root = SpanData(
        name="rag.query",
        trace_id=trace_id,
        span_id=root_span_id,
        parent_span_id=None,
        start_unix_nano=_to_nanos(start_ts),
        end_unix_nano=_to_nanos(end_ts),
        attributes=root_attrs,
    )
    return [root, *spans]


def _phase_attributes(e: Event) -> dict[str, Any]:
    """Pull span attributes from a retrieval/generation event payload."""
    p = e.payload
    attrs: dict[str, Any] = {}
    if e.event_type in _RETRIEVAL_TYPES:
        if "chunk_ids" in p:
            attrs["rag.retrieval.chunk_count"] = len(p["chunk_ids"])
        for key in ("retrieval_mode", "reranker", "snapshot_id", "latency_ms"):
            if key in p and p[key] is not None:
                attrs[f"rag.retrieval.{key}"] = p[key]
    elif e.event_type in _GENERATION_TYPES:
        for key in ("model", "prompt_tokens", "completion_tokens", "latency_ms"):
            if key in p and p[key] is not None:
                attrs[f"rag.generation.{key}"] = p[key]
    return attrs


# ── OTLP/JSON serialisation ───────────────────────────────────────────────────


def _otlp_attr_value(value: Any) -> dict[str, Any]:
    """Wrap a Python value in an OTLP AnyValue."""
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _otlp_attributes(attrs: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"key": k, "value": _otlp_attr_value(v)} for k, v in attrs.items()]


def _otlp_span(span: SpanData) -> dict[str, Any]:
    out: dict[str, Any] = {
        "traceId": span.trace_id,
        "spanId": span.span_id,
        "name": span.name,
        "kind": _KIND_INTERNAL,
        "startTimeUnixNano": str(span.start_unix_nano),
        "endTimeUnixNano": str(span.end_unix_nano),
        "attributes": _otlp_attributes(span.attributes),
        "status": {"code": 0},
    }
    if span.parent_span_id:
        out["parentSpanId"] = span.parent_span_id
    return out


def to_otlp(spans: list[SpanData], service_name: str = "rag-timetravel") -> dict[str, Any]:
    """
    Serialise spans into an OTLP/JSON ``ExportTraceServiceRequest`` dict.

    The result is ready to POST to an OTLP/HTTP ``/v1/traces`` collector
    (Phoenix, Langfuse, Jaeger, ...), or to inspect/store as JSON.
    """
    from rag_timetravel import __version__

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": _otlp_attributes({"service.name": service_name})
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "rag_timetravel", "version": __version__},
                        "spans": [_otlp_span(s) for s in spans],
                    }
                ],
            }
        ]
    }
