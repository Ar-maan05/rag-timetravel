"""Shared similarity and set-diff helpers for retrieval comparison."""

from __future__ import annotations

import math


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def jaccard(a: str, b: str) -> float:
    """Jaccard similarity on word sets."""
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def chunk_set_diff(
    left_ids: set[str],
    right_ids: set[str],
) -> tuple[list[str], list[str], set[str]]:
    """Return (added, removed, shared) chunk id sets."""
    added = list(right_ids - left_ids)
    removed = list(left_ids - right_ids)
    shared = left_ids & right_ids
    return added, removed, shared


def recall_at_k(expected: set[str], actual: set[str]) -> float:
    """Fraction of expected items found in actual. Returns 1.0 when expected is empty."""
    if not expected:
        return 1.0
    return len(expected & actual) / len(expected)
