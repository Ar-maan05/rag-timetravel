"""
tests/test_observability.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Tests for OTLP trace export: span construction from the event log and OTLP/JSON
serialisation. Runs offline with a stub embedder and mocked LLM.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.events import (
    Event,
    EventType,
    generation_executed,
    query_completed,
    query_received,
    retrieval_executed,
)
from rag_timetravel.observability.spans import build_spans, to_otlp


class MockEmbedder:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def _mock_response(answer="ok"):
    choice = MagicMock()
    choice.message.content = answer
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.prompt_tokens = 11
    resp.usage.completion_tokens = 7
    return resp


def _synthetic_query_events(query_id="q1"):
    """A hand-built, well-ordered set of query events with known timestamps."""
    base = 1_700_000_000.0
    e1 = query_received(query_id, "what is the refund policy?", "cfg-1")
    object.__setattr__(e1, "timestamp", base)
    e2 = retrieval_executed(
        query_id,
        "snap-1",
        ["c1", "c2"],
        [0.1, 0.2],
        latency_ms=12.0,
        retrieval_mode="hybrid",
        reranker="lexical-overlap-v1",
    )
    object.__setattr__(e2, "timestamp", base + 0.05)
    e3 = generation_executed(query_id, "mock/model", 11, 7, "ok", latency_ms=30.0)
    object.__setattr__(e3, "timestamp", base + 0.10)
    e4 = query_completed(query_id, 120.0)
    object.__setattr__(e4, "timestamp", base + 0.12)
    return [e1, e2, e3, e4]


# ── Span construction ─────────────────────────────────────────────────────────


def test_build_spans_empty():
    assert build_spans([]) == []


def test_build_spans_structure():
    spans = build_spans(_synthetic_query_events())
    names = [s.name for s in spans]
    assert names[0] == "rag.query"
    assert "rag.retrieval" in names
    assert "rag.generation" in names

    root = spans[0]
    assert root.parent_span_id is None
    # children share the trace and point at the root
    for child in spans[1:]:
        assert child.trace_id == root.trace_id
        assert child.parent_span_id == root.span_id


def test_span_ids_are_valid_hex_lengths():
    spans = build_spans(_synthetic_query_events())
    for s in spans:
        assert len(s.trace_id) == 32
        assert len(s.span_id) == 16
        int(s.trace_id, 16)  # parseable
        int(s.span_id, 16)


def test_retrieval_span_carries_mode_and_chunk_count():
    spans = build_spans(_synthetic_query_events())
    retrieval = next(s for s in spans if s.name == "rag.retrieval")
    assert retrieval.attributes["rag.retrieval.chunk_count"] == 2
    assert retrieval.attributes["rag.retrieval.retrieval_mode"] == "hybrid"
    assert retrieval.attributes["rag.retrieval.reranker"] == "lexical-overlap-v1"


def test_generation_span_duration_from_latency():
    spans = build_spans(_synthetic_query_events())
    gen = next(s for s in spans if s.name == "rag.generation")
    # latency_ms was 30 -> ~30ms span
    assert 29.0 <= gen.duration_ms() <= 31.0
    assert gen.attributes["rag.generation.prompt_tokens"] == 11


def test_replay_events_map_to_same_span_names():
    base = 1_700_000_100.0
    events = [
        Event(
            event_type=EventType.REPLAY_STARTED,
            query_id="r1",
            payload={"text": "q", "snapshot_id": "s1", "lancedb_version": 3},
            timestamp=base,
        ),
        Event(
            event_type=EventType.REPLAY_RETRIEVAL_EXECUTED,
            query_id="r1",
            payload={"chunk_ids": ["c1"], "scores": [0.5], "retrieval_mode": "bm25"},
            timestamp=base + 0.01,
        ),
        Event(
            event_type=EventType.REPLAY_GENERATION_EXECUTED,
            query_id="r1",
            payload={"answer": "ok", "model": "mock/model"},
            timestamp=base + 0.02,
        ),
        Event(
            event_type=EventType.REPLAY_COMPLETED,
            query_id="r1",
            payload={"latency_ms": 40.0},
            timestamp=base + 0.03,
        ),
    ]
    spans = build_spans(events)
    names = {s.name for s in spans}
    assert {"rag.query", "rag.retrieval", "rag.generation"} <= names
    assert spans[0].attributes["rag.replay"] is True


# ── OTLP serialisation ────────────────────────────────────────────────────────


def test_to_otlp_shape_and_typed_attributes():
    spans = build_spans(_synthetic_query_events())
    payload = to_otlp(spans)

    rs = payload["resourceSpans"]
    assert len(rs) == 1
    scope_spans = rs[0]["scopeSpans"][0]
    otlp_spans = scope_spans["spans"]
    assert len(otlp_spans) == len(spans)

    # service.name resource attribute present
    res_attrs = rs[0]["resource"]["attributes"]
    assert any(a["key"] == "service.name" for a in res_attrs)

    # times serialised as strings (OTLP/JSON uint64 convention)
    s0 = otlp_spans[0]
    assert isinstance(s0["startTimeUnixNano"], str)
    assert isinstance(s0["endTimeUnixNano"], str)

    # int attributes -> intValue string; chunk_count is an int
    retrieval = next(s for s in otlp_spans if s["name"] == "rag.retrieval")
    chunk_attr = next(a for a in retrieval["attributes"] if a["key"] == "rag.retrieval.chunk_count")
    assert chunk_attr["value"] == {"intValue": "2"}


def test_root_span_omits_parent_in_otlp():
    spans = build_spans(_synthetic_query_events())
    payload = to_otlp(spans)
    otlp_spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    root = next(s for s in otlp_spans if s["name"] == "rag.query")
    assert "parentSpanId" not in root


# ── End-to-end via TraceExporter ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_trace_exporter_end_to_end(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.observability.exporter import TraceExporter

    cfg = PipelineConfig(model="mock/model", top_k=1, auto_snapshot_every=0, chunk_size=20)
    pipeline = await RAGPipeline.create(str(tmp_path), cfg, embedder=MockEmbedder())
    await pipeline.ingest("a.txt", "the refund policy is thirty days")
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_response())):
        result = await pipeline.query("refund policy?")

    exporter = TraceExporter(pipeline)
    payload = await exporter.to_otlp(result.query_id)
    names = [s["name"] for s in payload["resourceSpans"][0]["scopeSpans"][0]["spans"]]
    assert "rag.query" in names
    assert "rag.retrieval" in names
    assert "rag.generation" in names

    # Unknown id -> no spans
    assert await exporter.spans_for("nope") == []
    await pipeline.aclose()
