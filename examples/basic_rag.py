"""
examples/basic_rag.py
~~~~~~~~~~~~~~~~~~~~~

A minimal end-to-end example: ingest two documents, run a query,
take a snapshot, and inspect the event trace.

Run with:
    python examples/basic_rag.py

Requirements:
    - Ollama running locally with `ollama pull gemma3` (or change model below)
    - pip install rag-timetravel
"""

import asyncio

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline

DOCS = {
    "refund_policy.txt": """
        Our refund policy allows returns within 30 days of purchase.
        Items must be unused and in original packaging.
        Digital products are non-refundable once downloaded.
        To initiate a return, email support@example.com with your order number.
    """,
    "shipping_info.txt": """
        We ship to over 50 countries worldwide.
        Standard shipping takes 5-7 business days.
        Express shipping (2-3 days) is available for an additional fee.
        Free shipping on orders over $50 within the US.
        International orders may be subject to customs duties.
    """,
}


async def main():
    # Create pipeline (stored in ./demo_project/)
    config = PipelineConfig(
        model="ollama/gemma3",        # change to "gpt-4o" if you have OpenAI access
        embedder_model="all-MiniLM-L6-v2",
        top_k=3,
        auto_snapshot_every=0,        # manual snapshots only for this demo
    )
    pipeline = await RAGPipeline.create("./demo_project", config)
    print("Pipeline created.\n")

    # ── Ingest ─────────────────────────────────────────────────────────────────
    for filename, text in DOCS.items():
        doc_id = await pipeline.ingest(filename, text)
        print(f"Ingested {filename} → {doc_id[:8]}...")

    # ── Snapshot ───────────────────────────────────────────────────────────────
    snap = await pipeline.take_snapshot(label="initial-docs")
    print(f"\nSnapshot taken: {snap['snapshot_id'][:8]}... (LanceDB v{snap['lancedb_version']})")

    # ── Query ──────────────────────────────────────────────────────────────────
    question = "What is the refund policy for digital products?"
    print(f"\nQuery: {question!r}")

    result = await pipeline.query(question)
    print(f"\nAnswer:\n{result.answer}")
    print(f"\nquery_id: {result.query_id}")
    print(f"latency:  {result.total_latency_ms:.0f} ms")

    # ── Event trace ────────────────────────────────────────────────────────────
    print("\n── Event trace ─────────────────────────────────────────────────")
    trace = await pipeline.get_event_trace(result.query_id)
    for event in trace:
        import datetime
        ts = datetime.datetime.fromtimestamp(event["timestamp"]).strftime("%H:%M:%S")
        print(f"  {ts}  {event['event_type']}")

    print("\n✓ Done. Project saved to ./demo_project/")
    print("  Run the API with: rag-timetravel serve --project ./demo_project")


if __name__ == "__main__":
    asyncio.run(main())
