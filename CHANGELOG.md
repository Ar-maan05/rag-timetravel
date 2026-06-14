# CHANGELOG

## 0.1.0 (unreleased)

### Added
- `EventStore`: async append-only SQLite event log (JSON payloads) with indices on query_id, timestamp, event_type
- `PipelineConfig`: versioned pipeline configuration dataclass with `from_dict`/`from_json` (tolerates unknown keys for forward-compatible replay)
- `RAGPipeline`: orchestrates ingest and query, emitting 5 events per query; honors a per-call `top_k`; `aclose()` for clean shutdown
- `IndexManager`: LanceDB wrapper that pins historical reads to a dataset version via LanceDB's native `checkout`; snapshots are O(1) metadata records
- `Embedder` protocol with `SentenceTransformerEmbedder` (optional `[local]` extra) and `OpenAICompatibleEmbedder`
- `ReplayEngine`: replays past queries against the reconstructed historical index version
- `Comparator` / `DiffReport`: diffs two query executions on retrieval, answer similarity, and latency, with `to_dict()` and `to_text()` renderers
- `diff.report.render_html`: self-contained HTML diff report
- FastAPI server (`/ingest`, `/query`, `/query/{id}`, `/replay`, `/replay/as-of`, `/diff`, `/diff/{left}/{right}/html`, `/snapshots`, `/snapshot`, `/events`, `/health`) with lifespan-managed pipeline
- Typer CLI: `ingest`, `snapshot`, `query` (`--top-k`), `replay`, `diff` (`--html`), `trace`, `snapshots`, `serve`
- `py.typed` marker; package ships type information
- GitHub Actions CI: lint, typecheck, test on Python 3.11 and 3.12
- Examples: `basic_rag.py`, `replay_demo.py`, `diff_demo.py`
- Test suite (30 tests) covering the event store, pipeline, replay, diff, API, and an index-versioning regression test that verifies historical retrieval is reproduced exactly
