"""
examples/replay_demo.py
~~~~~~~~~~~~~~~~~~~~~~~~

Demonstrates time-travel debugging:
1. Ingest v1 docs → query → save query_id
2. Ingest v2 docs (updated policy) → query again
3. Replay the original query against the v1 snapshot
4. Diff the two answers to see exactly what changed

Run after basic_rag.py (reuses the ./demo_project directory), or stand-alone.
"""

import asyncio

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.diff.comparator import Comparator
from rag_timetravel.replay.engine import ReplayEngine

V1_DOC = """
    Refund policy v1: Returns accepted within 14 days.
    Contact us at old-support@example.com.
"""

V2_DOC = """
    Refund policy v2 (updated): Returns now accepted within 30 days.
    We have extended our return window due to customer feedback.
    Contact us at support@example.com.
"""

QUESTION = "How many days do I have to return a product?"


async def main():
    config = PipelineConfig(
        model="ollama/gemma3",
        auto_snapshot_every=0,
    )
    pipeline = await RAGPipeline.create("./replay_demo_project", config)
    engine = ReplayEngine(pipeline)
    comparator = Comparator(pipeline)

    # ── Step 1: V1 docs ────────────────────────────────────────────────────────
    print("── Step 1: Ingest v1 policy ─────────────────────────────────────")
    await pipeline.ingest("policy_v1.txt", V1_DOC)
    snap1 = await pipeline.take_snapshot(label="v1-policy")
    print(f"Snapshot v1: {snap1['snapshot_id'][:8]}... (LanceDB v{snap1['lancedb_version']})")

    result_v1 = await pipeline.query(QUESTION)
    print(f"\nQuery:  {QUESTION!r}")
    print(f"Answer: {result_v1.answer}")
    print(f"ID:     {result_v1.query_id}")

    # ── Step 2: V2 docs ────────────────────────────────────────────────────────
    print("\n── Step 2: Ingest v2 policy (updated return window) ─────────────")
    await pipeline.ingest("policy_v2.txt", V2_DOC)
    snap2 = await pipeline.take_snapshot(label="v2-policy")
    print(f"Snapshot v2: {snap2['snapshot_id'][:8]}... (LanceDB v{snap2['lancedb_version']})")

    result_v2 = await pipeline.query(QUESTION)
    print(f"\nQuery:  {QUESTION!r}")
    print(f"Answer: {result_v2.answer}")
    print(f"ID:     {result_v2.query_id}")

    # ── Step 3: Replay v1 query ────────────────────────────────────────────────
    print("\n── Step 3: Replay v1 query through v1 snapshot ──────────────────")
    replay = await engine.replay(result_v1.query_id)
    print(f"Replayed answer: {replay.answer}")
    print(f"Snapshot used:   {replay.snapshot_id[:8]}...")
    print(f"LanceDB version: {replay.lancedb_version}")

    # ── Step 4: Diff ───────────────────────────────────────────────────────────
    print("\n── Step 4: Diff v1 vs v2 ────────────────────────────────────────")
    report = await comparator.compare(result_v1.query_id, result_v2.query_id)
    print(report.to_text())

    print("\n✓ Project saved to ./replay_demo_project/")
    print("  To explore further:")
    print("  rag-timetravel serve --project ./replay_demo_project")
    print(f"  rag-timetravel trace --query-id {result_v1.query_id} --project ./replay_demo_project")


if __name__ == "__main__":
    asyncio.run(main())
