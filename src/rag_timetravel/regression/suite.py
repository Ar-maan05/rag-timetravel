"""Golden query suite persistence."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GoldenQuery:
    """One golden query with expected retrieval results."""

    text: str
    expected_chunk_ids: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)
    top_k: int | None = None
    expected_answer_contains: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "expected_chunk_ids": self.expected_chunk_ids,
            "expected_sources": self.expected_sources,
            "top_k": self.top_k,
            "expected_answer_contains": self.expected_answer_contains,
        }

    @classmethod
    def from_dict(cls, d: dict) -> GoldenQuery:
        import dataclasses

        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class GoldenSuite:
    """A persisted set of golden queries."""

    queries: list[GoldenQuery]
    created_at: float = field(default_factory=time.time)
    embedder_model: str = ""

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_dict(self) -> dict:
        return {
            "queries": [q.to_dict() for q in self.queries],
            "created_at": self.created_at,
            "embedder_model": self.embedder_model,
        }

    @classmethod
    def from_json(cls, raw: str) -> GoldenSuite:
        return cls.from_dict(json.loads(raw))

    @classmethod
    def from_dict(cls, d: dict) -> GoldenSuite:
        import dataclasses

        known = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known and k != "queries"}
        queries = [GoldenQuery.from_dict(q) for q in d.get("queries", [])]
        return cls(queries=queries, **filtered)

    @classmethod
    def load(cls, path: str | Path) -> GoldenSuite:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")
