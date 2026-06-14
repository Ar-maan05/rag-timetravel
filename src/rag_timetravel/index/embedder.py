"""
rag_timetravel.index.embedder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pluggable embedding interface.

All embedders implement the `Embedder` protocol: a single async method
`embed(texts)` that returns a 2-D float array of shape (N, D).

Built-in implementations
------------------------
SentenceTransformerEmbedder
    Uses a local sentence-transformers model. Zero API cost.
    Default model: "all-MiniLM-L6-v2" (384-dim, ~80 MB).

OpenAICompatibleEmbedder
    Calls any OpenAI-compatible /embeddings endpoint via httpx.
    Works with OpenAI, Ollama, LM Studio, etc.

Adding your own
---------------
Implement the Embedder protocol and pass an instance to PipelineConfig or
directly to IndexManager:

    class MyEmbedder:
        async def embed(self, texts: list[str]) -> list[list[float]]:
            ...
        @property
        def dim(self) -> int:
            return 768
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Minimal interface all embedders must satisfy."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return embeddings for each text. Shape: (len(texts), self.dim)."""
        ...

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        ...


class SentenceTransformerEmbedder:
    """
    Local embedder backed by sentence-transformers.

    The model is loaded once on first call and cached for the lifetime of
    the object. No API keys required.

    Parameters
    ----------
    model_name:
        Any model from https://www.sbert.net/docs/pretrained_models.html
        "all-MiniLM-L6-v2" is a good default: fast, 384-dim, MIT licence.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None  # lazy-loaded SentenceTransformer

    def _load(self) -> None:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "SentenceTransformerEmbedder requires the optional 'local' "
                    "extra. Install it with: pip install 'rag-timetravel[local]' "
                    "(or use an OpenAI-compatible embedder instead)."
                ) from e
            self._model = SentenceTransformer(self.model_name)

    @property
    def dim(self) -> int:
        self._load()
        return self._model.get_sentence_embedding_dimension()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts. Runs synchronously inside the same thread (CPU-bound)."""
        self._load()
        # SentenceTransformer.encode is synchronous; fine for local inference.
        # For high-throughput async use, wrap in asyncio.to_thread().
        vectors: np.ndarray = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


class OpenAICompatibleEmbedder:
    """
    Embedder that calls any OpenAI-compatible /v1/embeddings endpoint.

    Works with: OpenAI, Azure OpenAI, Ollama, LM Studio, Together AI, etc.

    Parameters
    ----------
    model:
        Model identifier string (e.g. "text-embedding-3-small", "nomic-embed-text").
    base_url:
        Base URL of the API (e.g. "http://localhost:11434/v1" for Ollama).
    api_key:
        API key. Defaults to "ollama" for local servers that don't need one.
    embedding_dim:
        Must be provided because we can't infer it without an API call.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "ollama",
        embedding_dim: int = 1536,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._dim = embedding_dim

    @property
    def dim(self) -> int:
        return self._dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        import httpx

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": texts},
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()

        # OpenAI response: data["data"][i]["embedding"]
        items = sorted(data["data"], key=lambda x: x["index"])
        return [item["embedding"] for item in items]


def get_embedder(model_name: str) -> Embedder:
    """
    Factory that returns the right embedder based on the model string.

    Convention
    ----------
    "openai/<model>"   → OpenAICompatibleEmbedder pointing at OpenAI
    "ollama/<model>"   → OpenAICompatibleEmbedder pointing at localhost:11434
    anything else      → SentenceTransformerEmbedder
    """
    if model_name.startswith("openai/"):
        import os

        return OpenAICompatibleEmbedder(
            model=model_name.split("/", 1)[1],
            base_url="https://api.openai.com/v1",
            api_key=os.environ.get("OPENAI_API_KEY", ""),
            embedding_dim=1536,
        )
    if model_name.startswith("ollama/"):
        return OpenAICompatibleEmbedder(
            model=model_name.split("/", 1)[1],
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            embedding_dim=768,  # nomic-embed-text default; override if needed
        )
    # Default: local sentence-transformers
    return SentenceTransformerEmbedder(model_name=model_name)
