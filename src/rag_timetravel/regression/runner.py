"""Run golden-query regression tests against the live index."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rag_timetravel.diff.metrics import recall_at_k
from rag_timetravel.regression.suite import GoldenQuery, GoldenSuite

if TYPE_CHECKING:
    from rag_timetravel.core.pipeline import RAGPipeline


@dataclass
class QueryRegressionRow:
    """Regression result for a single golden query."""

    text: str
    passed: bool
    source_recall: float
    chunk_recall: float
    drift: float
    missing_sources: list[str] = field(default_factory=list)
    missing_chunks: list[str] = field(default_factory=list)
    answer_check_failed: bool = False

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "passed": self.passed,
            "source_recall": self.source_recall,
            "chunk_recall": self.chunk_recall,
            "drift": self.drift,
            "missing_sources": self.missing_sources,
            "missing_chunks": self.missing_chunks,
            "answer_check_failed": self.answer_check_failed,
        }


@dataclass
class RegressionReport:
    """Aggregate regression test results."""

    rows: list[QueryRegressionRow]
    threshold: float
    exit_code: int = 0

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.rows if r.passed)

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.rows if not r.passed)

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "passed": self.passed_count,
            "failed": self.failed_count,
            "exit_code": self.exit_code,
            "rows": [r.to_dict() for r in self.rows],
        }

    def to_text(self) -> str:
        lines = [
            f"Regression report (threshold={self.threshold:.2f})",
            f"  Passed: {self.passed_count}/{len(self.rows)}",
            f"  Failed: {self.failed_count}/{len(self.rows)}",
            f"  Exit code: {self.exit_code}",
            "",
        ]
        for row in self.rows:
            status = "PASS" if row.passed else "FAIL"
            lines.append(f"[{status}] {row.text!r}")
            lines.append(
                f"  source_recall={row.source_recall:.3f}  "
                f"chunk_recall={row.chunk_recall:.3f}  drift={row.drift:.3f}"
            )
            if row.missing_sources:
                lines.append(f"  missing sources: {row.missing_sources}")
            if row.answer_check_failed:
                lines.append("  answer substring check failed")
        return "\n".join(lines)


class RegressionRunner:
    """Capture and run golden query suites."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self._pipeline = pipeline

    async def capture(self, queries: list[str], top_k: int | None = None) -> GoldenSuite:
        """Run queries against the live index and record top-k as the baseline."""
        k_default = top_k or self._pipeline.config.top_k
        golden: list[GoldenQuery] = []

        for text in queries:
            k = k_default
            chunks = await self._pipeline.index.search(text, top_k=k)
            golden.append(
                GoldenQuery(
                    text=text,
                    expected_chunk_ids=[c.chunk_id for c in chunks],
                    expected_sources=list(dict.fromkeys(c.source for c in chunks)),
                    top_k=k,
                )
            )

        return GoldenSuite(
            queries=golden,
            created_at=time.time(),
            embedder_model=self._pipeline.config.embedder_model,
        )

    async def run(
        self,
        suite: GoldenSuite,
        threshold: float = 0.8,
        check_answers: bool = False,
    ) -> RegressionReport:
        """Run the suite against the live index and report drift."""
        rows: list[QueryRegressionRow] = []

        for gq in suite.queries:
            try:
                row = await self._run_one(gq, threshold, check_answers)
            except Exception:
                return RegressionReport(rows=rows, threshold=threshold, exit_code=2)
            rows.append(row)

        failed = any(not r.passed for r in rows)
        return RegressionReport(
            rows=rows,
            threshold=threshold,
            exit_code=1 if failed else 0,
        )

    async def _run_one(
        self,
        gq: GoldenQuery,
        threshold: float,
        check_answers: bool,
    ) -> QueryRegressionRow:
        k = gq.top_k or self._pipeline.config.top_k
        chunks = await self._pipeline.index.search(gq.text, top_k=k)

        actual_sources = {c.source for c in chunks}
        actual_chunks = {c.chunk_id for c in chunks}
        expected_sources = set(gq.expected_sources)
        expected_chunks = set(gq.expected_chunk_ids)

        source_recall = recall_at_k(expected_sources, actual_sources)
        chunk_recall = recall_at_k(expected_chunks, actual_chunks)
        if expected_sources and expected_chunks:
            primary_recall = min(source_recall, chunk_recall)
        elif expected_sources:
            primary_recall = source_recall
        else:
            primary_recall = chunk_recall
        drift = 1.0 - primary_recall

        answer_failed = False
        if check_answers and gq.expected_answer_contains:
            result = await self._pipeline.query(gq.text, top_k=k)
            answer_lower = result.answer.lower()
            answer_failed = any(s.lower() not in answer_lower for s in gq.expected_answer_contains)

        passed = primary_recall >= threshold and not answer_failed
        missing_sources = list(expected_sources - actual_sources)
        missing_chunks = list(expected_chunks - actual_chunks)

        return QueryRegressionRow(
            text=gq.text,
            passed=passed,
            source_recall=source_recall,
            chunk_recall=chunk_recall,
            drift=drift,
            missing_sources=missing_sources,
            missing_chunks=missing_chunks,
            answer_check_failed=answer_failed,
        )
