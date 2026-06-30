"""
tests/test_retrieval.py
~~~~~~~~~~~~~~~~~~~~~~~~

Unit tests for the advanced retrieval primitives (BM25, RRF fusion, rerankers)
and integration tests for hybrid/bm25 retrieval through the pipeline + replay.

Everything runs offline with a deterministic stub embedder, so no model
download, GPU, or network is required.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.retrieval.bm25 import BM25, tokenize
from rag_timetravel.retrieval.fusion import reciprocal_rank_fusion
from rag_timetravel.retrieval.rerank import (
    RerankCandidate,
    available_rerankers,
    get_reranker,
    register_reranker,
)


class WordEmbedder:
    """A tiny deterministic embedder: a bag-of-words vector over a fixed vocab.

    This makes vector search meaningful (similar text -> similar vector) while
    staying fully reproducible and dependency-free.
    """

    VOCAB = ["alpha", "beta", "gamma", "delta", "refund", "policy", "shipping"]

    @property
    def dim(self) -> int:
        return len(self.VOCAB)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            toks = set(tokenize(t))
            out.append([1.0 if w in toks else 0.0 for w in self.VOCAB])
        return out


# ── BM25 ────────────────────────────────────────────────────────────────────


def test_tokenize_lowercases_and_splits():
    assert tokenize("The Quick, Brown FOX!") == ["the", "quick", "brown", "fox"]


def test_bm25_ranks_term_matches_first():
    bm = BM25(
        [
            ("a", "the refund policy covers shipping"),
            ("b", "an unrelated document about cats"),
            ("c", "refund refund refund policy"),
        ]
    )
    ranked = bm.search("refund policy")
    ids = [cid for cid, _ in ranked]
    # "c" has the most refund/policy hits, "b" shares no terms and is dropped.
    assert ids[0] == "c"
    assert "b" not in ids
    assert set(ids) == {"a", "c"}


def test_bm25_empty_corpus_and_no_match():
    assert BM25([]).search("anything") == []
    bm = BM25([("a", "hello world")])
    assert bm.search("nonexistent terms") == []


def test_bm25_is_deterministic():
    corpus = [("a", "quick fox"), ("b", "quick quick fox"), ("c", "lazy dog")]
    r1 = BM25(corpus).search("quick")
    r2 = BM25(corpus).search("quick")
    assert r1 == r2


# ── Fusion ──────────────────────────────────────────────────────────────────


def test_rrf_alpha_one_follows_vector_order():
    fused = reciprocal_rank_fusion(["a", "b", "c"], ["c", "b", "a"], alpha=1.0)
    assert [cid for cid, _ in fused] == ["a", "b", "c"]


def test_rrf_alpha_zero_follows_bm25_order():
    fused = reciprocal_rank_fusion(["a", "b", "c"], ["c", "b", "a"], alpha=0.0)
    assert [cid for cid, _ in fused] == ["c", "b", "a"]


def test_rrf_union_of_ids():
    fused = reciprocal_rank_fusion(["a", "b"], ["c"], alpha=0.5)
    assert {cid for cid, _ in fused} == {"a", "b", "c"}


def test_rrf_clamps_alpha():
    # alpha outside [0,1] is clamped, not crashed
    reciprocal_rank_fusion(["a"], ["b"], alpha=5.0)
    reciprocal_rank_fusion(["a"], ["b"], alpha=-3.0)


# ── Rerankers ─────────────────────────────────────────────────────────────────


def test_identity_reranker_preserves_order():
    r = get_reranker("none")
    cands = [RerankCandidate("a", "x", 0.9), RerankCandidate("b", "y", 0.1)]
    assert r.rerank("q", cands) == [("a", 0.9), ("b", 0.1)]


def test_lexical_reranker_promotes_overlap():
    r = get_reranker("lexical-overlap-v1")
    cands = [
        RerankCandidate("a", "nothing relevant here", 0.99),
        RerankCandidate("b", "the refund policy explained", 0.01),
    ]
    out = r.rerank("refund policy", cands)
    # "b" covers both query terms and should jump to the front despite low score
    assert out[0][0] == "b"


def test_lexical_alias_resolves():
    assert get_reranker("lexical").name == "lexical-overlap-v1"


def test_unknown_reranker_raises():
    with pytest.raises(ValueError):
        get_reranker("does-not-exist")


def test_register_custom_reranker():
    class Reverse:
        name = "reverse-test"

        def rerank(self, query, candidates):
            return [(c.chunk_id, c.score) for c in reversed(candidates)]

    register_reranker("reverse-test", Reverse())
    assert "reverse-test" in available_rerankers()
    out = get_reranker("reverse-test").rerank(
        "q", [RerankCandidate("a", "", 1.0), RerankCandidate("b", "", 2.0)]
    )
    assert [cid for cid, _ in out] == ["b", "a"]


def test_cross_encoder_factory_does_not_load_eagerly():
    # Resolving the name must not import torch / download a model.
    r = get_reranker("cross-encoder/some-model")
    assert r.name == "cross-encoder/some-model"


# ── Integration: pipeline retrieval modes ─────────────────────────────────────


def _mock_response(answer="ok"):
    choice = MagicMock()
    choice.message.content = answer
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.prompt_tokens = 1
    resp.usage.completion_tokens = 1
    return resp


@pytest.mark.asyncio
async def test_bm25_mode_retrieves_lexical_match(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline

    cfg = PipelineConfig(
        model="mock/model",
        top_k=1,
        retrieval_mode="bm25",
        auto_snapshot_every=0,
        chunk_size=50,
    )
    pipeline = await RAGPipeline.create(str(tmp_path), cfg, embedder=WordEmbedder())
    await pipeline.ingest("doc-a.txt", "alpha beta gamma")
    await pipeline.ingest("doc-b.txt", "refund policy and shipping rules")

    chunks = await pipeline.index.search("refund policy", top_k=1)
    assert len(chunks) == 1
    assert chunks[0].source == "doc-b.txt"
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_hybrid_mode_returns_results(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline

    cfg = PipelineConfig(
        model="mock/model",
        top_k=2,
        retrieval_mode="hybrid",
        hybrid_alpha=0.5,
        auto_snapshot_every=0,
        chunk_size=50,
    )
    pipeline = await RAGPipeline.create(str(tmp_path), cfg, embedder=WordEmbedder())
    await pipeline.ingest("doc-a.txt", "alpha beta gamma delta")
    await pipeline.ingest("doc-b.txt", "refund policy shipping")

    chunks = await pipeline.index.search("refund policy", top_k=2)
    sources = {c.source for c in chunks}
    assert "doc-b.txt" in sources
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_reranker_applied_in_vector_mode(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline

    cfg = PipelineConfig(
        model="mock/model",
        top_k=2,
        retrieval_mode="vector",
        reranker="lexical-overlap-v1",
        auto_snapshot_every=0,
        chunk_size=50,
    )
    pipeline = await RAGPipeline.create(str(tmp_path), cfg, embedder=WordEmbedder())
    await pipeline.ingest("doc-a.txt", "alpha beta")
    await pipeline.ingest("doc-b.txt", "refund policy")
    chunks = await pipeline.index.search("refund policy", top_k=2)
    # lexical reranker should float the exact lexical match to the top
    assert chunks[0].source == "doc-b.txt"
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_invalid_retrieval_mode_raises(tmp_path):
    from rag_timetravel.core.pipeline import RAGPipeline

    cfg = PipelineConfig(model="mock/model", auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), cfg, embedder=WordEmbedder())
    await pipeline.ingest("a.txt", "alpha beta")
    with pytest.raises(ValueError):
        await pipeline.index.search("alpha", retrieval_mode="nonsense")
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_retrieval_event_records_mode(tmp_path):
    from rag_timetravel.core.events import EventType
    from rag_timetravel.core.pipeline import RAGPipeline

    cfg = PipelineConfig(
        model="mock/model",
        top_k=1,
        retrieval_mode="bm25",
        reranker="lexical-overlap-v1",
        auto_snapshot_every=0,
        chunk_size=50,
    )
    pipeline = await RAGPipeline.create(str(tmp_path), cfg, embedder=WordEmbedder())
    await pipeline.ingest("doc-b.txt", "refund policy shipping")
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_response())):
        result = await pipeline.query("refund policy")
    events = await pipeline.store.get_by_query_id(result.query_id)
    ret = next(e for e in events if e.event_type == EventType.RETRIEVAL_EXECUTED)
    assert ret.payload["retrieval_mode"] == "bm25"
    assert ret.payload["reranker"] == "lexical-overlap-v1"
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_replay_reproduces_historical_retrieval_mode(tmp_path):
    """A replay must use the retrieval mode stored with the snapshot's config,
    even after the live pipeline switches modes."""
    from rag_timetravel.core.pipeline import RAGPipeline
    from rag_timetravel.replay.engine import ReplayEngine

    cfg = PipelineConfig(
        model="mock/model",
        top_k=1,
        retrieval_mode="bm25",
        auto_snapshot_every=0,
        chunk_size=50,
    )
    pipeline = await RAGPipeline.create(str(tmp_path), cfg, embedder=WordEmbedder())
    await pipeline.ingest("doc-b.txt", "refund policy shipping")
    await pipeline.take_snapshot(label="bm25-era")

    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_response())):
        original = await pipeline.query("refund policy")

    # Live pipeline switches to a different mode + new config id.
    new_cfg = PipelineConfig.from_dict({**cfg.__dict__, "retrieval_mode": "vector"}).bump()
    await pipeline.update_config(new_cfg)

    engine = ReplayEngine(pipeline)
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_response())):
        replayed = await engine.replay(original.query_id)

    # Replay event should report the historical bm25 mode, not the live vector one.
    ret = next(
        e for e in replayed.events if e.payload.get("retrieval_mode") is not None
    )
    assert ret.payload["retrieval_mode"] == "bm25"
    await pipeline.aclose()
