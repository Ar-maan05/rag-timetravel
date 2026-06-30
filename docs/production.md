# Production guide

A complete, step-by-step guide to running rag-timetravel in a real work
environment. It assumes no prior knowledge of the project. By the end you will
have a versioned RAG index, a CI gate that fails builds on retrieval drift, and
the tooling to explain and debug any change to your retrieval quality.

Everything here is copy-pasteable. Replace the example paths and queries with
your own.

## Table of contents

1. [What this gives you](#1-what-this-gives-you)
2. [Requirements](#2-requirements)
3. [Install](#3-install)
4. [Choose an embedder and an LLM](#4-choose-an-embedder-and-an-llm)
5. [Your first project in 5 minutes](#5-your-first-project-in-5-minutes)
6. [How a project is laid out on disk](#6-how-a-project-is-laid-out-on-disk)
7. [The core workflow: ingest, snapshot, query](#7-the-core-workflow-ingest-snapshot-query)
8. [Replay and diff: debugging a regression](#8-replay-and-diff-debugging-a-regression)
9. [Feature: regression testing as a CI gate](#9-feature-regression-testing-as-a-ci-gate)
10. [Feature: lineage tracing](#10-feature-lineage-tracing)
11. [Feature: embedding drift detection](#11-feature-embedding-drift-detection)
12. [Feature: cross-config comparison](#12-feature-cross-config-comparison)
13. [Feature: event-log retention](#13-feature-event-log-retention)
14. [Running the REST API](#14-running-the-rest-api)
15. [Running the MCP server](#15-running-the-mcp-server)
16. [Embedding rag-timetravel in your own application](#16-embedding-rag-timetravel-in-your-own-application)
17. [Deployment patterns](#17-deployment-patterns)
18. [Backup, restore, and data portability](#18-backup-restore-and-data-portability)
19. [Operational checklist](#19-operational-checklist)
20. [Troubleshooting](#20-troubleshooting)
21. [Command and endpoint reference](#21-command-and-endpoint-reference)

---

## 1. What this gives you

rag-timetravel records every retrieval and generation step as an immutable event
and versions the vector index automatically (using LanceDB's native dataset
versioning). That lets you:

- Reconstruct the index exactly as it existed at any past moment and re-run a
  query against it.
- Diff what was retrieved then versus now.
- Gate CI on retrieval drift with a golden-query suite.
- Explain why a result entered or dropped out of the top-k, traced back to the
  ingestion that caused it.
- Detect silent embedding regressions when models or ingestion change.
- Compare two pipeline configurations on real queries before you switch.

The deterministic, defensible core is the retrieval diff. Answer re-generation is
best-effort (remote LLMs drift and sample non-deterministically), so trust the
retrieval diff and treat replayed answers as informational.

---

## 2. Requirements

- Python 3.10 or newer.
- Disk space for your index (LanceDB stores vectors plus prior versions).
- One embedder and one generation model. You can run fully local (no API keys,
  no network) or use hosted APIs. See section 4.

No GPU is required. No external database is required: the event log is a single
SQLite file by default.

---

## 3. Install

The base install is lightweight:

```bash
pip install rag-timetravel
```

Optional extras, installed only if you need them:

```bash
pip install 'rag-timetravel[local]'     # local embeddings via sentence-transformers (pulls in torch)
pip install 'rag-timetravel[postgres]'  # PostgreSQL event-store backend (library component)
pip install 'rag-timetravel[mcp]'       # MCP server support
```

Verify the CLI is on your path:

```bash
rag-timetravel --help
```

If you plan to develop against the source instead:

```bash
git clone https://github.com/Ar-maan05/rag-timetravel
cd rag-timetravel
pip install -e ".[dev]"
pytest tests/
```

---

## 4. Choose an embedder and an LLM

rag-timetravel needs two models: an embedder (turns text into vectors for
retrieval) and a generation model (writes the answer). Both are selected by
string in `PipelineConfig`. Pick one row from each table.

### Embedder (`embedder_model`)

| Value | Backend | Notes |
|-------|---------|-------|
| `all-MiniLM-L6-v2` (default) | local sentence-transformers | 384-dim, ~80 MB, no network. Needs the `[local]` extra. |
| `openai/text-embedding-3-small` | OpenAI API | 1536-dim. Needs `OPENAI_API_KEY`. |
| `ollama/nomic-embed-text` | local Ollama server | 768-dim. Needs Ollama running on `localhost:11434`. |

The prefix decides the backend: `openai/...` calls OpenAI, `ollama/...` calls a
local Ollama server, anything else is treated as a sentence-transformers model.

### Generation model (`model`)

This is a [litellm](https://docs.litellm.ai/) model string, so any provider
litellm supports works:

| Value | Notes |
|-------|-------|
| `ollama/gemma3` (default) | local Ollama. `ollama pull gemma3` first. |
| `gpt-4o` | OpenAI. Needs `OPENAI_API_KEY`. |
| `anthropic/claude-...` | Anthropic. Needs `ANTHROPIC_API_KEY`. |

### Fully local setup (zero API cost, recommended for getting started)

```bash
pip install 'rag-timetravel[local]'
# install Ollama from https://ollama.ai, then:
ollama pull gemma3
```

Then use the default config (`embedder_model="all-MiniLM-L6-v2"`,
`model="ollama/gemma3"`).

### Hosted setup

```bash
export OPENAI_API_KEY="sk-..."
```

Then set `embedder_model="openai/text-embedding-3-small"` and `model="gpt-4o"`.

> Important: the embedder is part of the index. Do not change `embedder_model`
> on an existing project without re-ingesting. Different embedders produce
> different (and differently sized) vectors. See section 11 for how to detect
> this.

---

## 5. Your first project in 5 minutes

This walkthrough uses the CLI and the fully local setup. A "project" is just a
directory; rag-timetravel creates it for you.

```bash
# 1. Put some documents somewhere (.txt and .md are picked up).
mkdir -p ./docs
echo "Our return window is 30 days from delivery." > ./docs/returns.md

# 2. Ingest them into a new project directory.
rag-timetravel ingest ./docs --project ./my_project

# 3. Take a snapshot so the current index state is replayable later.
rag-timetravel snapshot --label "v1-docs" --project ./my_project

# 4. Ask a question. Save the printed query_id; you will use it for replay/diff.
rag-timetravel query "What is the return window?" --project ./my_project

# 5. List snapshots.
rag-timetravel snapshots --project ./my_project
```

That is a working, versioned, fully auditable RAG pipeline. Everything below
builds on these five commands.

---

## 6. How a project is laid out on disk

```
my_project/
  events.db          # SQLite event log (append-only history of everything)
  lancedb/           # LanceDB vector index, versioned automatically
    documents.lance/
  golden.json        # (optional) golden-query suite for CI, see section 9
```

The whole project is self-contained. To back it up or move it to another
machine, copy or rsync the directory. There is no separate database server to
manage by default.

Every command takes `--project` (or `-p`) to point at this directory. The
default is `./rag_project` if you omit it.

---

## 7. The core workflow: ingest, snapshot, query

### Ingest

```bash
# A single file, a directory, or a directory tree.
rag-timetravel ingest ./docs --project ./my_project
rag-timetravel ingest ./docs --recursive --project ./my_project
```

Ingestion chunks each document (by word count, controlled by `chunk_size` and
`chunk_overlap`), embeds the chunks, and writes them to the index. Each ingest
emits a `document.ingested` event.

### Snapshot

A snapshot records the current LanceDB version as a named, timestamped point you
can travel back to. Snapshots are O(1) metadata: no data is copied.

```bash
rag-timetravel snapshot --label "after-policy-update" --project ./my_project
```

Take a snapshot whenever you finish a meaningful batch of ingestion. You can also
automate this:

- Document-count based: set `auto_snapshot_every` in the config (snapshot after
  every N documents).
- Time based: use the `SnapshotScheduler` in code (section 16) to snapshot on an
  interval.

### Query

```bash
rag-timetravel query "What is the return window?" --project ./my_project --chunks
```

`--chunks` (or `-c`) prints the retrieved chunks and scores. `--top-k N` overrides
how many chunks are retrieved for this one query. The printed `query_id` is the
handle for replay and diff.

---

## 8. Replay and diff: debugging a regression

The classic scenario: an answer was good last month and is worse now. You want to
know what changed.

```bash
# Replay a past query against the index state it originally ran against.
rag-timetravel replay --query-id <uuid> --project ./my_project

# Or replay arbitrary text against the index as it existed at a past time.
rag-timetravel replay \
  --text "What is the return window?" \
  --as-of "2026-01-15T10:00:00" \
  --project ./my_project

# Diff two query executions (works on query_ids and replay_ids).
rag-timetravel diff --left <old_uuid> --right <new_uuid> --project ./my_project

# Add an HTML report you can open in a browser or attach to a ticket.
rag-timetravel diff --left <old_uuid> --right <new_uuid> --html report.html --project ./my_project
```

The diff shows three things: which chunks were added or removed, the answer
similarity (embedding cosine plus word overlap), and the latency delta.

There is also `bisect`, a "git bisect" for RAG: it binary-searches your snapshots
to find the exact one where an answer changed.

```bash
rag-timetravel bisect \
  --text "What is the return window?" \
  --contains "30 days" \
  --project ./my_project
```

---

## 9. Feature: regression testing as a CI gate

Goal: fail a build when retrieval quality drifts. You define golden queries with
their expected results once, then run them against the current index as a gate.

### Step 1: capture a baseline

Run this when your index is in a known-good state:

```bash
rag-timetravel test capture \
  "What is the return window?" \
  "How do I request a refund?" \
  --project ./my_project
```

This writes `my_project/golden.json` (override the path with `--suite`). It
records, for each query, the current top-k chunk ids and source files. Matching
is primarily on source files, which survive re-chunking, with chunk ids as a
secondary signal.

Commit `golden.json` to your repository.

### Step 2: run the gate

```bash
rag-timetravel test run --project ./my_project --threshold 0.8
echo $?   # 0 = all pass, 1 = drift past threshold, 2 = usage or IO error
```

For each query it computes `recall@k = |expected ∩ actual| / |expected|`. A query
fails when recall falls below `--threshold` (default 0.8) or an expected answer
substring is missing. The command prints a per-query report and exits with the
code above, so CI fails automatically on drift.

### Step 3: wire it into CI

GitHub Actions example:

```yaml
# .github/workflows/rag-regression.yml
name: RAG regression
on: [push, pull_request]
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install 'rag-timetravel[local]'
      # Rebuild the index from your source docs (kept in the repo or fetched here).
      - run: rag-timetravel ingest ./docs --project ./ci_project
      - run: rag-timetravel snapshot --label ci --project ./ci_project
      # Gate on the committed golden suite.
      - run: |
          cp golden.json ./ci_project/golden.json
          rag-timetravel test run --project ./ci_project --threshold 0.8
```

The final step returns non-zero on drift, which fails the job. Adjust the
threshold to your tolerance: 1.0 means "exact same sources", lower values allow
some movement.

> Tip: keep the embedder identical between capture and run. A different embedder
> will change retrieval and trip every query.

---

## 10. Feature: lineage tracing

Replay tells you what changed. Lineage explains why, by linking a retrieval
change back to the ingestion that caused it.

```bash
# Explain the difference between two query runs.
rag-timetravel lineage --left <old_uuid> --right <new_uuid> --project ./my_project
```

For each chunk that entered or dropped out of the top-k, it produces a line like:

```
chunk 1a2b3c4d... (source=docs/returns.md) dropped from top-k after re-ingest at t=1718900000
```

Under the hood it diffs the two LanceDB snapshot versions behind the two runs,
maps each changed chunk to its source document, and finds the
`document.ingested` event between the two snapshot timestamps.

You can also diff two snapshots directly to see what changed at the index level:

```bash
rag-timetravel snapshot-diff --from <snapshot_id> --to <snapshot_id> --project ./my_project
# prints counts of chunks added / removed / re-chunked / modified
```

Get snapshot ids from `rag-timetravel snapshots`.

---

## 11. Feature: embedding drift detection

Goal: catch silent embedding regressions, for example when someone swaps the
embedder model or re-runs ingestion and the vectors quietly change.

```bash
# Scan all sources for drift between two snapshots (cosine below threshold is flagged).
rag-timetravel drift --from <snapshot_id> --to <snapshot_id> --threshold 0.9 --project ./my_project

# Focus on one source document.
rag-timetravel drift --from <snapshot_id> --to <snapshot_id> --source docs/returns.md --project ./my_project
```

Drift is measured as the cosine similarity of each source's centroid vector (the
mean of its chunk vectors) between the two snapshots. The centroid is robust to
re-chunking that changes the number of chunks. Output reads, per source:

```
docs/returns.md: centroid_cosine=0.412
```

A low cosine means the meaning of that document's embedding changed a lot. Two
special cases are handled for you:

- If the two snapshots used different `embedder_model` values, the report flags
  the model change explicitly.
- If the vector dimensionality changed (a different embedder family), the sources
  are reported as incomparable rather than producing a meaningless number.

Run this after any embedder change or large re-ingest, before promoting to
production.

---

## 12. Feature: cross-config comparison

Goal: answer "should I switch embedding model or change chunk size?" with
evidence instead of guesswork. This ingests the same corpus under two configs and
diffs the results on your real queries.

### Step 1: write two config files

A config file is the JSON form of `PipelineConfig`. Create `a.json`:

```json
{
  "embedder_model": "all-MiniLM-L6-v2",
  "model": "ollama/gemma3",
  "top_k": 4,
  "chunk_size": 256,
  "chunk_overlap": 32,
  "table_name": "documents"
}
```

And `b.json` (same, but `"chunk_size": 512`). You can also vary `embedder_model`,
`top_k`, etc. Unknown keys are ignored, so a minimal file with just the keys you
care about is fine.

### Step 2: compare

```bash
rag-timetravel compare-configs \
  --corpus ./docs \
  --config-a a.json \
  --config-b b.json \
  --query "What is the return window?" \
  --query "How do I request a refund?"
```

It builds two throwaway indexes (in temp directories), runs each query against
both, and prints per-query retrieval and answer differences plus aggregates (mean
retrieval overlap, mean answer similarity, latency delta). Pass `--query` more
than once to test several queries.

This is read-only with respect to your real project; nothing is written to it.

---

## 13. Feature: event-log retention

The event log is append-only and grows over time. Retention keeps it bounded.
This is an explicit, opt-in admin operation, never part of the query hot path.

```bash
# Preview what would be deleted (changes nothing).
rag-timetravel prune --max-snapshots 50 --max-age 30d --dry-run --project ./my_project

# Apply it.
rag-timetravel prune --max-snapshots 50 --max-age 30d --project ./my_project
```

- `--max-snapshots N` keeps the N most recent snapshots and prunes older snapshot
  metadata.
- `--max-age` drops events older than the cutoff. Accepts `30d`, `24h`, `3600s`,
  or a bare number of seconds. Replay events are compacted first.
- `--dry-run` reports counts without deleting.

Run it on a schedule (cron, a scheduled CI job, or the in-process
`RetentionScheduler` in section 16).

> Important caveat: pruning snapshot metadata removes the time-travel pointer.
> It does not delete the underlying LanceDB dataset versions, so any snapshot you
> keep stays fully replayable. rag-timetravel never deletes LanceDB versions for
> you, because doing so would break replay of older retained snapshots.

---

## 13a. Feature: hybrid retrieval and versioned rerankers

Retrieval strategy is part of `PipelineConfig`, so it is versioned and snapshot
along with everything else. That means a switch from dense vector search to
hybrid, or a reranker upgrade, is replayable and bisectable, not a silent
behaviour change.

Three modes via `retrieval_mode`:

- `vector` (default): dense ANN over the LanceDB vector column.
- `bm25`: a built-in, dependency-free Okapi BM25 lexical scorer over the chunk
  text. Good for exact-term and keyword-heavy queries.
- `hybrid`: reciprocal-rank fusion of the vector and BM25 result lists, weighted
  by `hybrid_alpha` (`1.0` = pure vector, `0.0` = pure BM25, `0.5` = balanced).

Rerankers reorder the candidate pool before the final top-k cut, named by
`reranker`:

- `none` (default), `lexical-overlap-v1` (deterministic, dependency-free), or
  `cross-encoder/<model>` for real neural reranking (needs the `[local]` extra).

```bash
# Ad-hoc overrides on a single query (no config file needed):
rag-timetravel query "refund policy" \
  --mode hybrid --alpha 0.4 --reranker lexical-overlap-v1 --project ./my_project
```

```python
config = PipelineConfig(
    retrieval_mode="hybrid",
    hybrid_alpha=0.5,
    reranker="lexical-overlap-v1",
    candidate_pool=20,   # 0 = auto (max(top_k * 4, 20))
)
```

Because the mode and reranker name are persisted with each snapshot, `replay`
reconstructs the exact strategy that produced a past answer, even after the live
pipeline has moved on to a different one.

---

## 13b. Feature: cloud index storage (S3 / GCS / Azure)

Keep the SQLite event log local but put the LanceDB index on an object store.
Replay works unchanged because LanceDB versions the dataset manifests in the
bucket, so checking out a historical version reads straight from the cloud.

```python
pipeline = await RAGPipeline.create(
    "./my_project",                          # events.db stays here
    index_uri="s3://my-bucket/rag-index",    # index lives in the bucket
    storage_options={"AWS_REGION": "us-west-2"},  # optional; merged with env
)
```

From the CLI, set an environment variable and every command targets the cloud
index transparently:

```bash
export RAG_TIMETRAVEL_INDEX_URI="s3://my-bucket/rag-index"
export AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_REGION=us-west-2
rag-timetravel ingest ./docs --recursive --project ./my_project
rag-timetravel query "refund policy" --project ./my_project
```

Supported URI schemes: `s3://`, `s3a://`, `gs://`, `gcs://`, `az://`, `abfs://`,
`abfss://`. Credentials and region come from `storage_options` merged with the
standard `AWS_*` / `GOOGLE_*` / `AZURE_*` environment variables.

> The event store is SQLite, which needs a POSIX filesystem; only the index
> goes to the object store. For a fully shared deployment, use the PostgreSQL
> event store (section 17) alongside a cloud index.

---

## 13c. Feature: exporting traces to OpenTelemetry

Every query records a precise, timestamped trace in the event log. Export it as
OpenTelemetry spans to any OTLP/HTTP collector (Phoenix, Langfuse, Jaeger,
Tempo, Honeycomb, ...).

```bash
# Write the OTLP/JSON payload to a file (or omit --out for stdout).
rag-timetravel export-traces --query-id <id> --out trace.json --project ./my_project
```

```python
from rag_timetravel.observability import TraceExporter

exporter = TraceExporter(pipeline)
otlp = await exporter.to_otlp(query_id)   # plain dict, no extra deps
# POST it to your collector:
#   curl -X POST $OTLP_ENDPOINT/v1/traces -H 'content-type: application/json' -d @trace.json

# Or emit live spans through a configured OpenTelemetry SDK ([otel] extra):
await exporter.export_otel(query_id)
```

The payload is a root `rag.query` span with `rag.retrieval` and `rag.generation`
children carrying retrieval mode, reranker, token counts, and per-phase latency.
Replays produce the same span shape (`rag.replay=true` on the root), so an
original and its replay line up directly in a tracing UI. Over HTTP, the same
payload is available at `GET /traces/{query_id}/otlp`.

---

## 14. Running the REST API

Expose the whole system over HTTP, including a web dashboard.

```bash
rag-timetravel serve --project ./my_project --host 127.0.0.1 --port 8000
```

Then open:

- `http://127.0.0.1:8000/ui` for the dashboard (browse query traces, take
  snapshots, run the comparator, bisect, view snapshot diffs and drift).
- `http://127.0.0.1:8000/docs` for interactive OpenAPI docs.

Example calls:

```bash
# Ingest
curl -X POST localhost:8000/ingest \
  -H 'content-type: application/json' \
  -d '{"source":"returns.md","text":"Our return window is 30 days."}'

# Query
curl -X POST localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"text":"What is the return window?","top_k":4}'

# Run the regression suite over HTTP
curl -X POST localhost:8000/regression/run -H 'content-type: application/json' -d '{}'

# Lineage between two runs
curl localhost:8000/lineage/<left_query_id>/<right_query_id>
```

See section 21 for the full endpoint list.

> Security note: the API has no authentication built in. Bind it to `127.0.0.1`
> for local use, and put it behind a reverse proxy with auth and TLS before
> exposing it on a network. The `/ingest` and `/compare-configs` endpoints accept
> server-side paths and content, so treat the API as a trusted-network service.

---

## 15. Running the MCP server

rag-timetravel ships an MCP server so an MCP-capable assistant can ingest, query,
replay, diff, snapshot, and bisect against your project.

```bash
pip install 'rag-timetravel[mcp]'
rag-timetravel mcp --project ./my_project
```

To register it with an MCP client (for example a desktop assistant), point the
client at the command. A typical client config entry looks like:

```json
{
  "mcpServers": {
    "rag-timetravel": {
      "command": "rag-timetravel",
      "args": ["mcp", "--project", "/absolute/path/to/my_project"]
    }
  }
}
```

The server runs over stdio and opens the pipeline on first use.

---

## 16. Embedding rag-timetravel in your own application

Everything the CLI does is available as a Python API. The pipeline is async.

```python
import asyncio
from rag_timetravel import RAGPipeline, PipelineConfig, ReplayEngine, Comparator

async def main():
    config = PipelineConfig(
        embedder_model="all-MiniLM-L6-v2",
        model="ollama/gemma3",
        top_k=4,
        chunk_size=512,
        chunk_overlap=64,
        auto_snapshot_every=10,   # 0 disables document-count snapshots
    )
    pipeline = await RAGPipeline.create("./my_project", config)
    try:
        await pipeline.ingest("returns.md", "Our return window is 30 days.")
        await pipeline.take_snapshot(label="v1")

        result = await pipeline.query("What is the return window?")
        print(result.answer, result.query_id)

        # Replay and diff
        engine = ReplayEngine(pipeline)
        replay = await engine.replay(result.query_id)

        cmp = Comparator(pipeline)
        report = await cmp.compare(result.query_id, replay.replay_id)
        print(report.to_text())
    finally:
        await pipeline.aclose()

asyncio.run(main())
```

The advanced features each have a small public class:

```python
# Regression gate
from rag_timetravel.regression import RegressionRunner
runner = RegressionRunner(pipeline)
suite = await runner.capture(["What is the return window?"])
suite.save("golden.json")
report = await runner.run(suite, threshold=0.8)
assert report.exit_code == 0

# Lineage
from rag_timetravel.lineage import LineageTracer
print((await LineageTracer(pipeline).explain(old_id, new_id)).to_text())

# Embedding drift
from rag_timetravel.drift import EmbeddingDriftDetector
drift = await EmbeddingDriftDetector(pipeline).scan(version_a, version_b, threshold=0.9)

# Cross-config comparison
from rag_timetravel.compare import compare_configs
cmp_report = await compare_configs("./docs", config_a, config_b, ["What is the return window?"])

# Retention, one-shot or scheduled
from rag_timetravel.core.retention import RetentionPolicy, apply_retention, RetentionScheduler
await apply_retention(pipeline.store, RetentionPolicy(max_snapshots=50, max_event_age_seconds=30*86400))

# Time-based snapshotting in a long-running app
from rag_timetravel.core.scheduler import SnapshotScheduler
async with SnapshotScheduler(pipeline, interval_seconds=3600):
    ...  # snapshots are taken on the interval while this block runs
```

Use a custom embedder by implementing two methods and passing it to `create`:

```python
class MyEmbedder:
    @property
    def dim(self) -> int:
        return 768
    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...  # return one vector per text

pipeline = await RAGPipeline.create("./my_project", config, embedder=MyEmbedder())
```

---

## 17. Deployment patterns

### A. Single machine, embedded in your app (simplest)

Run the pipeline in-process (section 16). The event log and index live in a
project directory on local disk. This is the right default for most teams.

### B. Standalone API service

Run `rag-timetravel serve` behind a reverse proxy (nginx, Caddy) that terminates
TLS and adds authentication. Mount the project directory on persistent storage.
Pin one process per project directory: SQLite and the LanceDB handle are owned by
the serving process, so do not point multiple writer processes at the same
project directory concurrently.

### C. CI-only regression gate

You do not need a long-running service to get value. Rebuild the index in CI from
your source documents, then run `test run` against the committed golden suite
(section 9). This catches retrieval regressions on every pull request.

### Notes on the event-store backend

By default the event log is SQLite, which is the supported production path for the
bundled pipeline. A PostgreSQL event-store backend ships as a library component
(`rag_timetravel.core.event_store_pg`, install with the `[postgres]` extra) for
teams who want to build a custom integration around a shared Postgres log. The
out-of-the-box `RAGPipeline`, CLI, and API use SQLite; wiring Postgres into the
pipeline is a custom integration, not a flag.

---

## 18. Backup, restore, and data portability

The entire history is the project directory. To back up:

```bash
tar czf my_project-backup.tgz ./my_project
# or
rsync -a ./my_project/ /backups/my_project/
```

To restore, unpack the directory and point `--project` at it. Because snapshots
are LanceDB version pointers stored in `events.db`, a directory copy preserves
full replay capability.

Before backing up or shipping a project, consider running `prune` (section 13) to
bound its size, then `vacuum` is applied automatically as part of retention to
reclaim SQLite space.

---

## 19. Operational checklist

A practical routine for running this in production:

- Snapshot after every meaningful ingestion batch (or set `auto_snapshot_every`,
  or run `SnapshotScheduler`).
- Capture a golden suite from a known-good state and commit `golden.json`.
- Gate every pull request with `test run` (section 9).
- After any embedder or model change, run `drift` between the pre- and
  post-change snapshots before promoting (section 11).
- When an answer regresses, use `lineage` to find the cause and `bisect` to find
  the snapshot (sections 8 and 10).
- Use `compare-configs` to justify config changes with evidence (section 12).
- Schedule `prune` to keep the event log bounded (section 13).
- Back up the project directory on your normal cadence (section 18).
- Keep the embedder fixed for the life of a project; changing it means
  re-ingesting.

---

## 20. Troubleshooting

**`ImportError` about sentence-transformers when querying.**
You are using a local embedder without the extra. Run
`pip install 'rag-timetravel[local]'`, or switch to an `openai/...` or
`ollama/...` embedder.

**LLM calls fail or hang.**
Check the generation model. For `ollama/...` make sure Ollama is running and the
model is pulled (`ollama pull gemma3`). For hosted models make sure the API key
env var is set (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.).

**Replayed answers differ slightly from the original.**
Expected. Retrieval replay is faithful; answer generation is best-effort because
LLMs are non-deterministic. Trust the retrieval diff.

**The regression gate fails after a model change.**
A different embedder changes retrieval and will trip the suite. Re-capture the
golden baseline with the new embedder if the change is intentional, and review
the drift report (section 11) to confirm the change is acceptable.

**`Snapshot not found` from `snapshot-diff` or `drift`.**
Pass snapshot ids, not labels. Get them from `rag-timetravel snapshots`.

**No snapshot exists yet for a replay or query.**
Take at least one snapshot after ingestion. Without a snapshot, replay falls back
to the live index and notes the degradation.

**Concurrent writers corrupt or lock the database.**
Run one writer process per project directory. For multi-reader access, use the
REST API as the single owner of the project.

---

## 21. Command and endpoint reference

### CLI commands

| Command | Purpose |
|---------|---------|
| `ingest <path>` | Ingest a file or directory (`--recursive` for trees) |
| `snapshot` | Take a manual snapshot (`--label`) |
| `query <text>` | Run a query (`--top-k`, `--chunks`, `--mode`, `--alpha`, `--reranker`) |
| `replay` | Replay a `--query-id`, or `--text` with `--as-of` |
| `diff` | Diff `--left` and `--right` runs (`--html` for a report) |
| `trace` | Print the full event trace for a `--query-id` |
| `snapshots` | List all snapshots |
| `bisect` | Binary-search snapshots (`--contains` / `--not-contains`) |
| `test capture <queries...>` | Capture a golden-query suite |
| `test run` | Run the suite as a gate (`--threshold`); exit 0/1/2 |
| `lineage` | Explain why retrieval changed between two runs |
| `snapshot-diff` | Chunk-set diff between two snapshots (`--from`/`--to`) |
| `drift` | Embedding drift between two snapshots (`--threshold`, `--source`) |
| `compare-configs` | Compare two configs over a corpus (`--corpus`, `--config-a/b`, `--query`) |
| `prune` | Apply retention (`--max-snapshots`, `--max-age`, `--dry-run`) |
| `export-traces` | Export a query trace as OTLP/JSON (`--query-id`, `--out`, `--otel`) |
| `serve` | Start the REST API and dashboard (`--host`, `--port`) |
| `mcp` | Start the MCP server |

All commands take `--project` / `-p` (default `./rag_project`). Set
`RAG_TIMETRAVEL_INDEX_URI` to open the index from an object store (S3/GCS/Azure).

### REST endpoints

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/ingest` | Ingest a document |
| POST | `/query` | Run a query |
| GET | `/query/{query_id}` | Event trace for a query |
| POST | `/replay` | Replay a past query |
| POST | `/replay/as-of` | Replay text at a historical timestamp |
| POST | `/diff` | Diff two runs (JSON) |
| GET | `/diff/{left}/{right}/html` | Rendered HTML diff |
| GET | `/snapshots` | List snapshots |
| POST | `/snapshot` | Take a snapshot |
| GET | `/snapshots/{a}/{b}/diff` | Chunk-set diff between snapshots |
| GET | `/lineage/{left}/{right}` | Lineage explanation |
| GET | `/drift/{a}/{b}` | Embedding drift between snapshots |
| GET | `/traces/{query_id}/otlp` | Export a query trace as OTLP/JSON |
| POST | `/regression/run` | Run the golden-query suite |
| POST | `/compare-configs` | Compare two configs over a corpus |
| GET | `/events` | Query the raw event log |
| GET | `/health` | Health check |
| GET | `/ui` | Web dashboard |

Interactive docs are served at `/docs` when the API is running.
