"""
tests/test_api.py
~~~~~~~~~~~~~~~~~

API integration tests driving the FastAPI app in-process with httpx's
ASGITransport. LLM calls are mocked; embeddings use a deterministic stub.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from rag_timetravel.api.server import create_app
from rag_timetravel.core.config import PipelineConfig
from rag_timetravel.core.pipeline import RAGPipeline


class MockEmbedder:
    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(hash(t) % 100) / 100, 0.1, 0.2, 0.3] for t in texts]


def _mock_llm(answer: str):
    choice = MagicMock()
    choice.message.content = answer
    resp = MagicMock()
    resp.choices = [choice]
    resp.usage.prompt_tokens = 7
    resp.usage.completion_tokens = 3
    return resp


@pytest_asyncio.fixture
async def client(tmp_path):
    config = PipelineConfig(auto_snapshot_every=0)
    pipeline = await RAGPipeline.create(str(tmp_path), config, embedder=MockEmbedder())
    app = create_app(pipeline)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_ingest_query_and_trace(client):
    r = await client.post("/ingest", json={"source": "a.txt", "text": "alpha beta gamma"})
    assert r.status_code == 200

    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("hi"))):
        r = await client.post("/query", json={"text": "what?", "top_k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "hi"
    qid = body["query_id"]

    r = await client.get(f"/query/{qid}")
    assert r.status_code == 200
    assert len(r.json()["events"]) == 5

    r = await client.get("/query/does-not-exist")
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_diff_json_and_html(client):
    await client.post("/ingest", json={"source": "a.txt", "text": "shared content here"})
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("answer one"))):
        q1 = (await client.post("/query", json={"text": "q"})).json()["query_id"]
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("answer two"))):
        q2 = (await client.post("/query", json={"text": "q"})).json()["query_id"]

    r = await client.post("/diff", json={"left_query_id": q1, "right_query_id": q2})
    assert r.status_code == 200
    assert "answer_similarity" in r.json()

    r = await client.get(f"/diff/{q1}/{q2}/html")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "rag-timetravel diff" in r.text
    assert "answer one" in r.text and "answer two" in r.text


@pytest.mark.asyncio
async def test_snapshots_and_events(client):
    await client.post("/ingest", json={"source": "a.txt", "text": "content for snapshot"})
    r = await client.post("/snapshot", json={"label": "manual"})
    assert r.status_code == 200
    assert r.json()["label"] == "manual"

    r = await client.get("/snapshots")
    assert len(r.json()["snapshots"]) == 1

    r = await client.get("/events", params={"event_type": "document.ingested"})
    assert r.status_code == 200
    assert r.json()["count"] == 1

    r = await client.get("/events", params={"event_type": "bogus.type"})
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_ui_endpoints(client):
    r = await client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "rag-timetravel Dashboard" in r.text

    r = await client.get("/ui")
    assert r.status_code == 200
    assert "rag-timetravel Dashboard" in r.text


@pytest.mark.asyncio
async def test_bisect_endpoint(client):
    await client.post("/ingest", json={"source": "a.txt", "text": "The refund window is 30 days."})
    await client.post("/snapshot", json={"label": "snap-1"})

    await client.post(
        "/ingest",
        json={"source": "b.txt", "text": "No returns or refunds are available."},
    )
    await client.post("/snapshot", json={"label": "snap-2"})

    # Test bad request validation
    r = await client.post("/bisect", json={"query_text": "refund policy"})
    assert r.status_code == 400

    r = await client.post(
        "/bisect",
        json={"query_text": "refund policy", "contains": "yes", "not_contains": "no"},
    )
    assert r.status_code == 400

    # Test bisection execution
    async def _fake_acompletion(model, messages, **kwargs):
        prompt = messages[0]["content"]
        if "No returns" in prompt:
            choice = MagicMock()
            choice.message.content = "no policy"
            resp = MagicMock()
            resp.choices = [choice]
            resp.usage.prompt_tokens = 7
            resp.usage.completion_tokens = 3
            return resp
        else:
            choice = MagicMock()
            choice.message.content = "yes refund policy"
            resp = MagicMock()
            resp.choices = [choice]
            resp.usage.prompt_tokens = 7
            resp.usage.completion_tokens = 3
            return resp

    with patch("litellm.acompletion", side_effect=_fake_acompletion):
        r = await client.post(
            "/bisect",
            json={"query_text": "What is the policy?", "contains": "refund", "top_k": 2},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True
    assert len(body["steps"]) == 2


@pytest.mark.asyncio
async def test_lineage_and_snapshot_diff_endpoints(client, tmp_path):
    await client.post("/ingest", json={"source": "a.txt", "text": "alpha content"})
    s1 = (await client.post("/snapshot", json={"label": "s1"})).json()
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("a1"))):
        q1 = (await client.post("/query", json={"text": "alpha"})).json()["query_id"]

    await client.post("/ingest", json={"source": "a.txt", "text": "alpha changed content"})
    s2 = (await client.post("/snapshot", json={"label": "s2"})).json()
    with patch("litellm.acompletion", new=AsyncMock(return_value=_mock_llm("a2"))):
        q2 = (await client.post("/query", json={"text": "alpha"})).json()["query_id"]

    r = await client.get(f"/lineage/{q1}/{q2}")
    assert r.status_code == 200
    assert "entries" in r.json()

    r = await client.get(f"/snapshots/{s1['snapshot_id']}/{s2['snapshot_id']}/diff")
    assert r.status_code == 200
    assert "chunks_added" in r.json()


@pytest.mark.asyncio
async def test_drift_endpoint(client):
    await client.post("/ingest", json={"source": "a.txt", "text": "stable vectors here"})
    s1 = (await client.post("/snapshot", json={})).json()
    await client.post("/ingest", json={"source": "b.txt", "text": "other content"})
    s2 = (await client.post("/snapshot", json={})).json()

    r = await client.get(
        f"/drift/{s1['snapshot_id']}/{s2['snapshot_id']}",
        params={"threshold": 0.5},
    )
    assert r.status_code == 200
    assert "sources" in r.json()


@pytest.mark.asyncio
async def test_regression_run_endpoint(client, tmp_path):
    from rag_timetravel.regression.suite import GoldenQuery, GoldenSuite

    await client.post("/ingest", json={"source": "a.txt", "text": "alpha beta gamma"})
    suite_path = tmp_path / "golden.json"
    GoldenSuite(
        queries=[
            GoldenQuery(
                text="alpha",
                expected_sources=["a.txt"],
                top_k=2,
            )
        ],
        embedder_model="test",
    ).save(suite_path)

    r = await client.post(
        "/regression/run",
        json={"suite_path": str(suite_path), "threshold": 0.8},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["exit_code"] == 0
    assert "rows" in body
