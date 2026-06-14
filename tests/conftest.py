"""
tests/conftest.py
~~~~~~~~~~~~~~~~~
Shared fixtures for the rag-timetravel test suite.

All fixtures that touch the filesystem use tmp_path (pytest built-in) so tests
are isolated and leave no artefacts behind.

The suite runs against a real local LanceDB (cheap, no network) but mocks the
LLM (litellm) and uses a deterministic stub embedder, so no GPU, model
download, or API key is required. The `slow` marker is reserved for tests that
load real models or hit the network; none are marked slow today.
"""

from __future__ import annotations

import pytest_asyncio

from rag_timetravel.core.event_store import EventStore


@pytest_asyncio.fixture
async def store():
    """In-memory EventStore. Fast, no disk I/O."""
    s = await EventStore.create(":memory:")
    yield s
    await s.close()


@pytest_asyncio.fixture
async def file_store(tmp_path):
    """On-disk EventStore in a temp directory."""
    s = await EventStore.create(str(tmp_path / "events.db"))
    yield s
    await s.close()
