"""
examples/hybrid_and_traces_demo.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Demonstrates the v1.2.0 features:

1. Hybrid retrieval (vector + BM25) with a versioned reranker.
2. Exporting a query's event-log trace as OpenTelemetry / OTLP spans.

Uses a deterministic stub embedder and a mocked LLM, so it runs offline with no
GPU, API key, or network. Run it directly:

    python examples/hybrid_and_traces_demo.py
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.observability import TraceExporter

DOCS = {
    "returns.md": "Our refund policy gives customers a 30 day return window.",
    "shipping.md": "Standard shipping takes five business days worldwide.",
    "warranty.md": "All products carry a two year limited hardware warranty.",
}

QUESTION = "what is the refund policy?"


class StubEmbedder:
    """Tiny bag-of-words embedder so vector search is meaningful and offline."""

    VOCAB = ["refund", "policy", "return", "shipping", "warranty", "window"]

    @property
    def dim(self) -> int:
        return len(self.VOCAB)

    async def embed(self, texts):
        out = []
        for t in texts:
            toks = set(t.lower().split())
            out.append([1.0 if w in toks else 0.0 for w in self.VOCAB])
        return out


def _mock_llm():
    choice = MagicMock()
    choice.message.content = "You have 30 days to return a product."
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.prompt_tokens = 42
    resp.usage.completion_tokens = 12
    return resp


async def main():
    config = PipelineConfig(
        model="mock/model",
        top_k=2,
        retrieval_mode="hybrid",        # fuse vector + BM25
        hybrid_alpha=0.5,
        reranker="lexical-overlap-v1",  # versioned, deterministic reranker
        auto_snapshot_every=0,
        chunk_size=50,
    )
    pipeline = await RAGPipeline.create(
        "./hybrid_demo_project", config, embedder=StubEmbedder()
    )

    for source, text in DOCS.items():
        await pipeline.ingest(source, text)
    await pipeline.take_snapshot(label="initial")

    print("== Hybrid retrieval ==")
    chunks = await pipeline.index.search(QUESTION, top_k=2)
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] {c.source}  score={c.score:.4f}")

    print("\n== Query + OTLP trace export ==")
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm())):
        result = await pipeline.query(QUESTION)
    print(f"  answer:   {result.answer}")
    print(f"  query_id: {result.query_id}")

    exporter = TraceExporter(pipeline)
    otlp = await exporter.to_otlp(result.query_id)
    spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    print(f"  exported {len(spans)} OTLP spans:")
    for s in spans:
        dur_ms = (int(s["endTimeUnixNano"]) - int(s["startTimeUnixNano"])) / 1e6
        print(f"    - {s['name']:<16} {dur_ms:7.1f} ms")

    # The full OTLP/JSON payload below can be POSTed to any OTLP/HTTP collector
    # (Phoenix, Langfuse, Jaeger, ...).
    print("\n== OTLP/JSON (truncated) ==")
    print(json.dumps(otlp, indent=2)[:600] + "\n  ...")

    await pipeline.aclose()


if __name__ == "__main__":
    asyncio.run(main())
