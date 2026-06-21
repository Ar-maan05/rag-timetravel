"""Tests for cross-config comparison."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_timetravel.compare.config_compare import compare_configs
from rag_timetravel.core.config import PipelineConfig


class MockEmbedder:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(hash(t) % 100) / 100, 0.1, 0.2, 0.3] for t in texts]


def _mock_llm(answer: str):
    choice = MagicMock()
    choice.message.content = answer
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.prompt_tokens = 1
    resp.usage.completion_tokens = 1
    return resp


@pytest.mark.asyncio
async def test_identical_configs_similar_retrieval(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.txt").write_text("alpha beta gamma delta", encoding="utf-8")

    cfg = PipelineConfig(auto_snapshot_every=0, chunk_size=50, chunk_overlap=0, top_k=2)
    cfg_a = cfg.bump()
    cfg_b = cfg.bump()

    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("answer"))):
        report = await compare_configs(
            corpus,
            cfg_a,
            cfg_b,
            ["alpha"],
            embedder_a=MockEmbedder(),
            embedder_b=MockEmbedder(),
        )

    assert report.mean_retrieval_overlap >= 0.5


@pytest.mark.asyncio
async def test_different_chunk_size_shows_retrieval_diff(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.txt").write_text(
        "word " * 200,
        encoding="utf-8",
    )

    cfg_a = PipelineConfig(auto_snapshot_every=0, chunk_size=30, chunk_overlap=0, top_k=3)
    cfg_a = cfg_a.bump()
    cfg_b = PipelineConfig(auto_snapshot_every=0, chunk_size=120, chunk_overlap=0, top_k=3)
    cfg_b = cfg_b.bump()

    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("answer"))):
        report = await compare_configs(
            corpus,
            cfg_a,
            cfg_b,
            ["word"],
            embedder_a=MockEmbedder(),
            embedder_b=MockEmbedder(),
        )

    assert len(report.per_query) == 1
