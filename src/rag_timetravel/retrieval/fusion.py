"""
rag_timetravel.retrieval.fusion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rank-fusion helpers for combining dense (vector) and lexical (BM25) results.

We use Reciprocal Rank Fusion (RRF) rather than score normalisation because the
two retrievers produce scores on incomparable scales (cosine/L2 distance vs.
BM25 magnitude). RRF only depends on *rank position*, which sidesteps the
normalisation problem entirely and is robust to outliers.

Weighted RRF
------------
The classic RRF score for a document is ``sum_over_lists 1 / (k + rank)``. We
add a per-list weight so ``hybrid_alpha`` can tilt the fusion toward vector or
lexical evidence:

    score(d) = alpha * 1/(k + rank_vec(d)) + (1 - alpha) * 1/(k + rank_bm25(d))

alpha = 1.0 -> pure vector ordering, alpha = 0.0 -> pure BM25, 0.5 -> balanced.
``k`` (the RRF constant, default 60) damps the contribution of low-ranked items.
"""

from __future__ import annotations

RRF_K = 60


def _rank_map(ordered_ids: list[str]) -> dict[str, int]:
    """Map id -> 1-based rank for the first occurrence of each id."""
    ranks: dict[str, int] = {}
    for position, doc_id in enumerate(ordered_ids, start=1):
        ranks.setdefault(doc_id, position)
    return ranks


def reciprocal_rank_fusion(
    vector_ids: list[str],
    bm25_ids: list[str],
    alpha: float = 0.5,
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """
    Fuse two ranked id lists into one, returned as (id, fused_score) desc.

    Parameters
    ----------
    vector_ids:
        Chunk ids ordered best-first by the vector retriever.
    bm25_ids:
        Chunk ids ordered best-first by the BM25 retriever.
    alpha:
        Weight on the vector list in [0, 1]. ``1 - alpha`` weights BM25.
    k:
        RRF damping constant.

    Ties (equal fused score) break on id for deterministic output.
    """
    alpha = min(1.0, max(0.0, alpha))
    vec_ranks = _rank_map(vector_ids)
    bm25_ranks = _rank_map(bm25_ids)

    fused: dict[str, float] = {}
    for doc_id in set(vec_ranks) | set(bm25_ranks):
        score = 0.0
        if doc_id in vec_ranks:
            score += alpha * (1.0 / (k + vec_ranks[doc_id]))
        if doc_id in bm25_ranks:
            score += (1.0 - alpha) * (1.0 / (k + bm25_ranks[doc_id]))
        fused[doc_id] = score

    ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked
