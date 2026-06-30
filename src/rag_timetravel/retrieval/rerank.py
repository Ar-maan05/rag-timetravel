"""
rag_timetravel.retrieval.rerank
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Versioned rerankers applied to a candidate pool before the final top-k cut.

Why "versioned"
---------------
A reranker is just as much a part of a RAG pipeline's behaviour as the embedder
or the chunker. Swapping ``ms-marco-MiniLM`` for a bigger cross-encoder can
silently reorder every answer's evidence. rag-timetravel stores the reranker
*name* in ``PipelineConfig`` and persists it with every snapshot, so replay
reconstructs the exact reranker that produced a past result. That makes "the
answer changed when we upgraded the reranker" a thing you can bisect, not guess.

Built-in rerankers
------------------
``none``
    Identity. Preserves the incoming fusion/vector order. Default.
``lexical-overlap-v1``
    Deterministic, dependency-free. Scores each candidate by the fraction of
    distinct query terms it contains (a cheap lexical cross-check). Useful as a
    stable default and as a test fixture; ordering is fully reproducible.
``cross-encoder/<model>``
    Real neural reranking via sentence-transformers' ``CrossEncoder`` (optional
    ``[local]`` extra). Lazy-loaded; only imported when actually selected.

Adding your own
---------------
Implement ``Reranker.rerank`` and register it::

    register_reranker("my-reranker-v2", MyReranker())
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from rag_timetravel.retrieval.bm25 import tokenize


@dataclass
class RerankCandidate:
    """One candidate handed to a reranker."""

    chunk_id: str
    text: str
    score: float  # incoming retrieval score (fusion / vector / bm25)


@runtime_checkable
class Reranker(Protocol):
    """A reranker reorders candidates for a query and assigns new scores."""

    name: str

    def rerank(
        self, query: str, candidates: list[RerankCandidate]
    ) -> list[tuple[str, float]]:
        """Return [(chunk_id, rerank_score), ...] ordered best-first."""
        ...


class IdentityReranker:
    """No-op reranker: keeps incoming order and scores."""

    name = "none"

    def rerank(
        self, query: str, candidates: list[RerankCandidate]
    ) -> list[tuple[str, float]]:
        return [(c.chunk_id, c.score) for c in candidates]


class LexicalOverlapReranker:
    """
    Deterministic reranker scoring candidates by query-term coverage.

    score = (# distinct query terms present in the chunk) / (# distinct query terms)

    Ties break on the incoming retrieval score, then chunk_id, so the ordering
    is fully reproducible across runs and machines.
    """

    name = "lexical-overlap-v1"

    def rerank(
        self, query: str, candidates: list[RerankCandidate]
    ) -> list[tuple[str, float]]:
        q_terms = set(tokenize(query))
        if not q_terms:
            return [(c.chunk_id, c.score) for c in candidates]

        scored: list[tuple[str, float, float]] = []
        for c in candidates:
            present = q_terms & set(tokenize(c.text))
            overlap = len(present) / len(q_terms)
            scored.append((c.chunk_id, overlap, c.score))

        scored.sort(key=lambda t: (-t[1], -t[2], t[0]))
        return [(chunk_id, overlap) for chunk_id, overlap, _ in scored]


class CrossEncoderReranker:
    """
    Neural reranker backed by sentence-transformers' CrossEncoder.

    Requires the optional ``local`` extra. The model is lazy-loaded on first
    use so importing this module (and listing available rerankers) never pulls
    in torch.
    """

    def __init__(self, model_name: str) -> None:
        self.name = f"cross-encoder/{model_name}"
        self._model_name = model_name
        self._model: Any = None

    def _load(self) -> None:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise ImportError(
                    "CrossEncoderReranker requires the optional 'local' extra. "
                    "Install it with: pip install 'rag-timetravel[local]' "
                    "(or use reranker='lexical-overlap-v1' / 'none')."
                ) from e
            self._model = CrossEncoder(self._model_name)

    def rerank(
        self, query: str, candidates: list[RerankCandidate]
    ) -> list[tuple[str, float]]:
        if not candidates:
            return []
        self._load()
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs)
        ranked = sorted(
            zip(candidates, scores),
            key=lambda cs: (-float(cs[1]), cs[0].chunk_id),
        )
        return [(c.chunk_id, float(s)) for c, s in ranked]


# ── Registry ──────────────────────────────────────────────────────────────────

_REGISTRY: dict[str, Reranker] = {
    IdentityReranker.name: IdentityReranker(),
    LexicalOverlapReranker.name: LexicalOverlapReranker(),
}

# Friendly aliases.
_ALIASES = {
    "lexical": LexicalOverlapReranker.name,
    "": IdentityReranker.name,
}


def register_reranker(name: str, reranker: Reranker) -> None:
    """Register (or override) a reranker under ``name``."""
    _REGISTRY[name] = reranker


def get_reranker(name: str | None) -> Reranker:
    """
    Resolve a reranker name to an instance.

    Recognises built-ins, registered rerankers, aliases, and the dynamic
    ``cross-encoder/<model>`` form. Unknown names raise ValueError rather than
    silently degrading, so a typo in a versioned config fails loudly.
    """
    key = (name or "none").strip()
    key = _ALIASES.get(key, key)

    if key in _REGISTRY:
        return _REGISTRY[key]

    if key.startswith("cross-encoder/"):
        model_name = key.split("/", 1)[1]
        reranker = CrossEncoderReranker(model_name)
        _REGISTRY[key] = reranker  # cache so the model loads once
        return reranker

    raise ValueError(
        f"Unknown reranker {name!r}. Built-ins: {sorted(_REGISTRY)} "
        "or 'cross-encoder/<model>'."
    )


def available_rerankers() -> list[str]:
    """Names of registered rerankers (excludes the dynamic cross-encoder form)."""
    return sorted(_REGISTRY)
