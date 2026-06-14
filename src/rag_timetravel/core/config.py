"""
rag_timetravel.core.config
~~~~~~~~~~~~~~~~~~~~~~~~~~~

PipelineConfig holds every setting that can change the behaviour of the RAG
pipeline: which embedding model, which LLM, chunk sizes, retrieval top-k, etc.

Configs are versioned: each unique config gets a UUID that is stored with every
snapshot and every QueryReceived event. This makes it possible to reconstruct
exactly how the pipeline was configured at any past point in time.

Usage
-----
    cfg = PipelineConfig()                         # all defaults
    cfg = PipelineConfig(model="gpt-4o", top_k=5)

    # Serialise for storage
    json_str = cfg.to_json()

    # Restore from storage
    cfg = PipelineConfig.from_json(json_str)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field


@dataclass
class PipelineConfig:
    """
    All tuneable knobs for one version of the RAG pipeline.

    Attributes
    ----------
    config_id:
        Auto-generated UUID. Changes whenever you call .bump() to signal
        that a new config version is active.
    embedder_model:
        sentence-transformers model name, or an OpenAI-compatible model string
        (e.g. "openai/text-embedding-3-small").
    model:
        litellm model string for generation (e.g. "ollama/gemma3", "gpt-4o").
    top_k:
        Number of chunks to retrieve per query.
    chunk_size:
        Target token count per chunk during ingestion.
    chunk_overlap:
        Token overlap between adjacent chunks.
    auto_snapshot_every:
        Take an automatic index snapshot after this many ingested documents.
        Set to 0 to disable automatic snapshots.
    table_name:
        Name of the LanceDB table used to store embeddings.
    """

    config_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedder_model: str = "all-MiniLM-L6-v2"
    model: str = "ollama/gemma3"
    top_k: int = 4
    chunk_size: int = 512
    chunk_overlap: int = 64
    auto_snapshot_every: int = 10
    table_name: str = "documents"

    def to_json(self) -> str:
        return json.dumps(
            {
                "config_id": self.config_id,
                "embedder_model": self.embedder_model,
                "model": self.model,
                "top_k": self.top_k,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "auto_snapshot_every": self.auto_snapshot_every,
                "table_name": self.table_name,
            }
        )

    @classmethod
    def from_json(cls, raw: str) -> PipelineConfig:
        return cls.from_dict(json.loads(raw))

    @classmethod
    def from_dict(cls, d: dict) -> PipelineConfig:
        """Build a config from a plain dict, ignoring unknown keys.

        Tolerating unknown keys means a config persisted by a newer version
        of the package can still be loaded by an older one during replay.
        """
        import dataclasses

        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    def bump(self) -> PipelineConfig:
        """Return a new PipelineConfig with a fresh config_id (all other values copied)."""
        import dataclasses

        copy = dataclasses.replace(self, config_id=str(uuid.uuid4()))
        return copy
