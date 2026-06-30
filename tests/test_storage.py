"""
tests/test_storage.py
~~~~~~~~~~~~~~~~~~~~~~

Tests for object-store URI detection and storage_options resolution, plus a
passthrough test proving a local pipeline still works when the cloud code path
is exercised. Real S3/GCS access is not tested here (no buckets in CI); the
plumbing and option assembly are.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.storage import is_object_store, resolve_storage_options


def test_is_object_store_detects_schemes():
    assert is_object_store("s3://bucket/db")
    assert is_object_store("s3a://bucket/db")
    assert is_object_store("gs://bucket/db")
    assert is_object_store("gcs://bucket/db")
    assert is_object_store("az://container/db")
    assert is_object_store("abfss://fs@acct.dfs.core.windows.net/db")


def test_is_object_store_rejects_local():
    assert not is_object_store("./lancedb")
    assert not is_object_store("/var/data/lancedb")
    assert not is_object_store("lancedb_data")
    assert not is_object_store("file:///tmp/db")


def test_resolve_local_returns_none():
    assert resolve_storage_options("./lancedb") is None
    assert resolve_storage_options("/abs/path") is None


def test_resolve_object_store_empty_env_returns_empty_dict():
    # Object store with no creds in env -> {} (not None), so callers can branch
    # on "is this cloud" reliably.
    opts = resolve_storage_options("s3://bucket/db", env={})
    assert opts == {}


def test_resolve_pulls_and_lowercases_env():
    env = {
        "AWS_ACCESS_KEY_ID": "AKIA",
        "AWS_SECRET_ACCESS_KEY": "secret",
        "AWS_REGION": "us-east-1",
        "UNRELATED": "ignored",
        "AWS_SESSION_TOKEN": "",  # empty values are skipped
    }
    opts = resolve_storage_options("s3://bucket/db", env=env)
    assert opts == {
        "aws_access_key_id": "AKIA",
        "aws_secret_access_key": "secret",
        "aws_region": "us-east-1",
    }


def test_explicit_overrides_env():
    env = {"AWS_REGION": "us-east-1"}
    opts = resolve_storage_options(
        "s3://bucket/db",
        explicit={"AWS_REGION": "eu-west-2", "endpoint": "http://minio:9000"},
        env=env,
    )
    assert opts["aws_region"] == "eu-west-2"
    assert opts["endpoint"] == "http://minio:9000"


# ── Integration: cloud code path with a local URI ─────────────────────────────


class MockEmbedder:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


@pytest.mark.asyncio
async def test_pipeline_with_index_uri_uses_separate_index(tmp_path):
    """index_uri points the LanceDB index at a different local dir than the
    event log; both should work together."""
    from rag_timetravel.core.pipeline import RAGPipeline

    proj = tmp_path / "proj"
    index_dir = tmp_path / "separate_index"
    cfg = PipelineConfig(model="mock/model", auto_snapshot_every=0, chunk_size=20)
    pipeline = await RAGPipeline.create(
        str(proj),
        cfg,
        embedder=MockEmbedder(),
        index_uri=str(index_dir),
    )
    await pipeline.ingest("a.txt", "hello world content")
    chunks = await pipeline.index.search("hello", top_k=1)
    assert len(chunks) == 1
    # Event log lives under the project dir, index lives under index_dir.
    assert (proj / "events.db").exists()
    assert index_dir.exists()
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_object_store_uri_forwards_storage_options(tmp_path):
    """For an s3:// URI, connect_async must be called WITH storage_options.

    We mock lancedb.connect_async so no real bucket is needed and assert the
    cloud branch is taken and credentials are forwarded.
    """
    import rag_timetravel.index.manager as mgr_mod
    from rag_timetravel.core.event_store import EventStore

    fake_table = MagicMock()
    fake_table.count_rows = AsyncMock(return_value=0)
    fake_db = MagicMock()
    fake_db.list_tables = AsyncMock(return_value=[])
    fake_db.create_table = AsyncMock(return_value=fake_table)

    connect = AsyncMock(return_value=fake_db)
    store = await EventStore.create(":memory:")
    cfg = PipelineConfig(model="mock/model")

    with patch.object(mgr_mod.lancedb, "connect_async", connect):
        await mgr_mod.IndexManager.create(
            db_path="s3://my-bucket/index",
            config=cfg,
            store=store,
            embedder=MockEmbedder(),
            storage_options={"AWS_REGION": "us-west-2"},
        )

    # connect_async was called with a storage_options kwarg containing our creds.
    assert connect.call_count == 1
    _, kwargs = connect.call_args
    assert "storage_options" in kwargs
    assert kwargs["storage_options"]["aws_region"] == "us-west-2"
    await store.close()
