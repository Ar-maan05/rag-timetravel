# CHANGELOG

## 1.1.0 - 2026-06-21

Pipeline-grade features that build on the existing event log, LanceDB version
pinning, and retrieval diff. See `docs/production.md` for the full usage guide.

### Added
- `IndexManager.list_chunks(version=, include_vector=)`: full-table scan at any
  historical LanceDB version, returning `ChunkRow`s (used by lineage and drift)
- `diff/metrics.py`: shared `cosine`, `jaccard`, `chunk_set_diff`, and
  `recall_at_k` helpers, extracted from the comparator so all features share one
  implementation
- Regression testing (`rag_timetravel.regression`): `GoldenQuery` / `GoldenSuite`
  and `RegressionRunner` (`capture` + `run`); `test capture` and `test run` CLI
  with a drift-gated exit code, and `POST /regression/run`
- Lineage tracing (`rag_timetravel.lineage`): `LineageTracer.diff_snapshots` and
  `explain`, attributing each top-k change to the ingest that caused it;
  `lineage` and `snapshot-diff` CLI, `GET /lineage/{left}/{right}` and
  `GET /snapshots/{a}/{b}/diff`
- Embedding drift detection (`rag_timetravel.drift`): `EmbeddingDriftDetector`
  with centroid cosine, embedder-swap detection, and dimension-change handling;
  `drift` CLI and `GET /drift/{a}/{b}`
- Event-log retention (`rag_timetravel.core.retention`): `RetentionPolicy`,
  `apply_retention`, and `RetentionScheduler`; new `prune_events`,
  `delete_events_by_types`, `prune_snapshots`, and `vacuum` on both the SQLite
  and Postgres stores; `prune` CLI with `--max-snapshots`, `--max-age`,
  `--dry-run`
- Cross-config comparison (`rag_timetravel.compare`): `compare_configs` ingests a
  corpus under two `PipelineConfig`s and diffs the results; `compare-configs` CLI
  and `POST /compare-configs`
- Web dashboard extensions: visual snapshot diff and drift views on top of the
  new endpoints
- Tests for every new feature (regression, lineage, drift, retention,
  config-compare) plus `list_chunks` versioning coverage

## 1.0.0 - 2026-06-14

First stable release. The pipeline, event store (SQLite and PostgreSQL), index
versioning, replay, diff, bisect, cron snapshots, web dashboard, and MCP server
are all in place, and the public API is now considered stable.

### Changed
- Moved the package to a `src/` layout (`src/rag_timetravel/`). No import
  changes for consumers; `import rag_timetravel` is unchanged.
- Updated CI, contributor docs, and the PR template to the new source path.

## 0.1.0 - 2026-06-14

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
