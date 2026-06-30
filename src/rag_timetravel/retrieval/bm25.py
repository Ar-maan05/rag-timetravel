"""
rag_timetravel.retrieval.bm25
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A small, dependency-free BM25 (Okapi) scorer over a chunk corpus.

Why a pure-Python implementation
--------------------------------
The whole point of rag-timetravel is reproducible, version-pinned retrieval.
A self-contained BM25 keeps the lexical leg of hybrid search:

* deterministic        - no tokenizer downloads, no native index files;
* version-aware         - it scores whatever chunk set you hand it, which means
  it works against any historical LanceDB version via ``list_chunks(version=)``;
* testable offline      - no model, GPU, or network required.

The corpus here is a query-debugging corpus (thousands of chunks, not billions),
so an O(N) scan per query is perfectly adequate and avoids a second index to
keep in sync with the vector table.

Tokenisation is intentionally simple (lowercase, split on non-alphanumeric).
Swap in a smarter tokeniser if you need CJK or stemming; the scoring math is
standard Okapi BM25 with the usual k1=1.5, b=0.75 defaults.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase + split on non-alphanumeric runs. Deterministic by construction."""
    return _TOKEN_RE.findall(text.lower())


@dataclass
class _Doc:
    doc_id: str
    tokens: list[str]
    counts: Counter[str]
    length: int


class BM25:
    """
    Okapi BM25 ranker built once over a list of (id, text) chunks.

    Usage
    -----
        bm25 = BM25([(chunk_id, text), ...])
        scored = bm25.search("refund policy", limit=10)
        # -> [(chunk_id, score), ...] sorted by score desc

    The ranker is immutable after construction; build a new one when the chunk
    set changes (e.g. for a different historical index version).
    """

    def __init__(
        self,
        corpus: list[tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[_Doc] = []
        df: Counter[str] = Counter()

        for doc_id, text in corpus:
            tokens = tokenize(text)
            counts = Counter(tokens)
            self._docs.append(_Doc(doc_id, tokens, counts, len(tokens)))
            df.update(counts.keys())

        self._n = len(self._docs)
        self._avgdl = (sum(d.length for d in self._docs) / self._n) if self._n else 0.0

        # Precompute idf with the BM25+ floor so common terms can't go negative.
        self._idf: dict[str, float] = {}
        for term, freq in df.items():
            self._idf[term] = math.log(1 + (self._n - freq + 0.5) / (freq + 0.5))

    def __len__(self) -> int:
        return self._n

    def score(self, query: str) -> dict[str, float]:
        """Return {doc_id: bm25_score} for every doc. Docs with score 0 included."""
        q_terms = tokenize(query)
        scores: dict[str, float] = {}
        if not self._docs:
            return scores

        for doc in self._docs:
            s = 0.0
            for term in q_terms:
                tf = doc.counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * doc.length / self._avgdl)
                s += idf * (tf * (self.k1 + 1)) / denom
            scores[doc.doc_id] = s
        return scores

    def search(self, query: str, limit: int | None = None) -> list[tuple[str, float]]:
        """Score all docs and return the top ``limit`` with a positive score.

        Docs that share no terms with the query (score 0) are dropped, so an
        all-miss query yields an empty list rather than arbitrary ties.
        """
        scored = [(doc_id, s) for doc_id, s in self.score(query).items() if s > 0.0]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))  # score desc, id asc for stability
        if limit is not None:
            scored = scored[:limit]
        return scored
