"""
rag_timetravel.bisect.engine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Binary search across snapshots to find when an answer changed.

Given a query text and a predicate (a callable that returns True/False for a
given answer), BisectEngine searches the ordered list of snapshots using binary
search (O(log n) LLM calls) to find the first snapshot where the predicate
flips from True to False or vice versa.

This is the "git bisect" of RAG: you describe what you're looking for (e.g.
"does the answer mention refund window?") and the engine finds the exact
snapshot where the answer changed.

Usage
-----
    from rag_timetravel.bisect.engine import BisectEngine

    engine = BisectEngine(pipeline)

    def contains_refund(answer: str) -> bool:
        return "refund" in answer.lower()

    result = await engine.bisect(
        query_text="What is the return window?",
        predicate=contains_refund,
    )

    if result.found:
        print(f"Answer changed at snapshot: {result.pivot_snapshot_id}")
        print(f"Last 'good' snapshot:  {result.good_snapshot_id}")
        print(f"First 'bad' snapshot:  {result.bad_snapshot_id}")
    else:
        print("Predicate was the same across all snapshots.")
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import litellm

from rag_timetravel.core.pipeline import _assemble_context, _build_prompt

if TYPE_CHECKING:
    from rag_timetravel.core.pipeline import RAGPipeline

logger = logging.getLogger(__name__)


@dataclass
class BisectStep:
    """One iteration of the binary search."""

    snapshot_id: str
    lancedb_version: int
    answer: str
    predicate_result: bool


@dataclass
class BisectResult:
    """
    The outcome of a bisect run.

    Attributes
    ----------
    query_text:
        The query that was bisected.
    found:
        True if the predicate flipped at some point in the snapshot history.
    pivot_snapshot_id:
        The first snapshot where the predicate returned False (if found).
    good_snapshot_id:
        The last snapshot where the predicate returned True (if found).
    bad_snapshot_id:
        Alias for pivot_snapshot_id; the first "bad" snapshot.
    steps:
        All intermediate BisectStep objects (for audit / debugging).
    snapshots_checked:
        Number of LLM calls made (always O(log n) of total snapshots).
    """

    query_text: str
    found: bool
    pivot_snapshot_id: str | None = None
    good_snapshot_id: str | None = None
    bad_snapshot_id: str | None = None
    steps: list[BisectStep] = field(default_factory=list)
    snapshots_checked: int = 0


Predicate = Callable[[str], bool]


class BisectEngine:
    """
    Binary search across snapshots to pinpoint when an answer changed.

    Parameters
    ----------
    pipeline:
        A live RAGPipeline. The engine uses its store, index, and config.
    """

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._pipeline = pipeline
        self._store = pipeline.store
        self._index = pipeline.index
        self._config = pipeline.config

    async def bisect(
        self,
        query_text: str,
        predicate: Predicate,
        top_k: int | None = None,
    ) -> BisectResult:
        """
        Find the first snapshot where `predicate(answer)` flips.

        The search runs from oldest to newest: it finds the boundary between
        the last snapshot where predicate returned True and the first snapshot
        where it returned False.

        Parameters
        ----------
        query_text:
            The query to run against each snapshot.
        predicate:
            A callable that accepts an answer string and returns True (good)
            or False (bad). The engine finds where it transitions from True
            to False.
        top_k:
            Chunks to retrieve per snapshot. Defaults to config.top_k.

        Returns
        -------
        BisectResult with pivot information and all intermediate steps.
        """
        snapshots = await self._store.list_snapshots()

        if not snapshots:
            return BisectResult(query_text=query_text, found=False)

        # list_snapshots returns newest-first; reverse to oldest-first for bisect
        snapshots = list(reversed(snapshots))

        steps: list[BisectStep] = []
        lo, hi = 0, len(snapshots) - 1

        # Check boundaries first to see if a transition even exists
        lo_step = await self._evaluate(snapshots[lo], query_text, top_k, predicate)
        steps.append(lo_step)
        hi_step = await self._evaluate(snapshots[hi], query_text, top_k, predicate)
        steps.append(hi_step)

        # If predicate is the same at both ends, no transition exists
        if lo_step.predicate_result == hi_step.predicate_result:
            return BisectResult(
                query_text=query_text,
                found=False,
                steps=steps,
                snapshots_checked=len(steps),
            )

        # Binary search for the pivot (last True -> first False boundary)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            mid_step = await self._evaluate(snapshots[mid], query_text, top_k, predicate)
            steps.append(mid_step)

            if mid_step.predicate_result:
                lo = mid
            else:
                hi = mid

        good = snapshots[lo]
        bad = snapshots[hi]

        logger.info(
            "Bisect complete: pivot between %s (good) and %s (bad) after %d LLM calls",
            good["snapshot_id"],
            bad["snapshot_id"],
            len(steps),
        )

        return BisectResult(
            query_text=query_text,
            found=True,
            pivot_snapshot_id=bad["snapshot_id"],
            good_snapshot_id=good["snapshot_id"],
            bad_snapshot_id=bad["snapshot_id"],
            steps=steps,
            snapshots_checked=len(steps),
        )

    # Internal ------------------------------------------------------------

    async def _evaluate(
        self,
        snapshot: dict,
        query_text: str,
        top_k: int | None,
        predicate: Predicate,
    ) -> BisectStep:
        """Run the query against one snapshot version and apply the predicate."""
        k = top_k or self._config.top_k
        version = snapshot["lancedb_version"]
        snapshot_id = snapshot["snapshot_id"]

        chunks = await self._index.search(query_text, top_k=k, version=version)
        context = _assemble_context(chunks)
        prompt = _build_prompt(query_text, context)

        response = await litellm.acompletion(
            model=self._config.model,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = response.choices[0].message.content or ""
        result = predicate(answer)

        logger.debug(
            "Bisect: snapshot=%s version=%d predicate=%s",
            snapshot_id,
            version,
            result,
        )

        return BisectStep(
            snapshot_id=snapshot_id,
            lancedb_version=version,
            answer=answer,
            predicate_result=result,
        )
