# CHANGELOG

## 1.2.0 - 2026-06-30

Closes out the "Future Explorations" roadmap: advanced retrieval replay, cloud
index storage, and observability export. All three build on the existing
event log + LanceDB version pinning so time-travel (replay / diff / bisect)
works across the new dimensions too.

### Added
- Advanced retrieval (`rag_timetravel.retrieval`): `retrieval_mode` config knob
  with `vector` (default), `bm25` (dependency-free Okapi BM25), and `hybrid`
  (reciprocal-rank fusion, weighted by `hybrid_alpha`). New `BM25`,
  `reciprocal_rank_fusion`, and a `Reranker` registry
- Versioned rerankers: `reranker` config knob applied to the candidate pool
  before the final top-k cut. Built-ins `none`, `lexical-overlap-v1`, and the
  dynamic `cross-encoder/<model>` (neural reranking via the `[local]` extra).
  Reranker name + mode are persisted with every snapshot, so `replay`
  reconstructs the exact retrieval strategy that produced a past answer
- `RetrievalExecuted` / replay retrieval events now record `retrieval_mode` and
  `reranker`; `rag-timetravel query` gains `--mode`, `--alpha`, `--reranker`
- Cloud storage backends (`rag_timetravel.core.storage`): `RAGPipeline.create`
  and `IndexManager.create` accept `index_uri` (e.g. `s3://`, `gs://`, `az://`)
  and `storage_options`. Object-store URIs are detected and credentials/region
  resolved from explicit options merged with the environment. The event log
  stays local; the index goes to the bucket and checkout/replay work unchanged.
  CLI honours `RAG_TIMETRAVEL_INDEX_URI`
- Observability (`rag_timetravel.observability`): `TraceExporter` turns a query
  (or replay) event log into OpenTelemetry spans. `to_otlp()` returns a
  dependency-free OTLP/JSON `ExportTraceServiceRequest` for any OTLP/HTTP
  collector (Phoenix, Langfuse, Jaeger, ...); `export_otel()` emits live spans
  via the SDK (`[otel]` extra). New `export-traces` CLI and
  `GET /traces/{query_id}/otlp` endpoint
- New `otel` optional extra; tests for every new feature (retrieval, fusion,
  rerankers, storage resolution + cloud passthrough, span construction + OTLP)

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
