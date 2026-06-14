"""
examples/diff_demo.py
~~~~~~~~~~~~~~~~~~~~~~

Shows the diff tool end to end and writes a self-contained HTML report.

The scenario: an index whose top document changes between two queries. The
diff surfaces exactly which chunks were added/removed, how scores shifted, and
how similar the two answers are.

Run with:
    python examples/diff_demo.py

Requirements:
    - Ollama running locally with `ollama pull gemma3` (or change the model)
    - pip install 'rag-timetravel[local]'   (for the default local embedder)
"""

import asyncio
import webbrowser
from pathlib import Path

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline
from rag_timetravel.diff.comparator import Comparator
from rag_timetravel.diff.report import render_html

QUESTION = "What is our refund window?"

V1 = "Refund policy: customers may return items within 14 days of delivery."
V2 = "Refund policy: the return window is now 30 days, up from the old 14 days."


async def main() -> None:
    config = PipelineConfig(model="ollama/gemma3", auto_snapshot_every=0)
    pipeline = await RAGPipeline.create("./diff_demo_project", config)
    comparator = Comparator(pipeline)

    try:
        # First query against the v1 policy.
        await pipeline.ingest("policy.txt", V1)
        await pipeline.take_snapshot(label="v1")
        before = await pipeline.query(QUESTION)
        print(f"Before: {before.answer}")

        # Policy updated, ask again.
        await pipeline.ingest("policy_v2.txt", V2)
        await pipeline.take_snapshot(label="v2")
        after = await pipeline.query(QUESTION)
        print(f"After:  {after.answer}")

        # Diff the two executions.
        report = await comparator.compare(before.query_id, after.query_id)
        print("\n" + report.to_text())

        out = Path("diff_report.html")
        out.write_text(render_html(report), encoding="utf-8")
        print(f"\nHTML report written to {out.resolve()}")
        try:
            webbrowser.open(out.resolve().as_uri())
        except Exception:
            pass
    finally:
        await pipeline.aclose()


if __name__ == "__main__":
    asyncio.run(main())
