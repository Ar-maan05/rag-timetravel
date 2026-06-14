# Contributing to rag-timetravel

Thanks for your interest in improving `rag-timetravel`. This project provides
event-sourced time-travel debugging for RAG pipelines, built on LanceDB's
native dataset versioning.

## Development setup

The project uses [uv](https://docs.astral.sh/uv/). One command installs the
package with all extras and dev tooling:

```bash
uv sync --all-extras --dev
```

That's everything: no separate venv or `pip install` step needed. Python 3.11+
is required.

## Running the checks

CI runs these four checks on Python 3.11, 3.12, and 3.13, and they must pass
before a PR can merge. Run them locally first:

```bash
uv run ruff check src/rag_timetravel/          # lint
uv run ruff format --check src/rag_timetravel/ # formatting (run without --check to fix)
uv run mypy src/rag_timetravel/               # static type checking
uv run pytest tests/ -m "not slow"        # fast tests (no GPU, no LLM, no network)
```

Code style is enforced by `ruff format`; please run it rather than hand-tuning
whitespace.

## Testing the PostgreSQL backend

The PostgreSQL event store tests are **skipped** unless `RAG_TEST_POSTGRES_URL`
is set; local development without Postgres is unaffected. To run them, point it
at a throwaway database:

```bash
docker run --rm -d -e POSTGRES_HOST_AUTH_METHOD=trust -p 5432:5432 postgres:16

RAG_TEST_POSTGRES_URL=postgresql://postgres@localhost:5432/postgres uv run pytest tests/
```

Each Postgres test drops and recreates its own table, so it does not wipe
unrelated data, but still use a throwaway database. CI provides a Postgres
service container and sets this automatically.

## Running slow tests (real models / network)

A small number of tests that load real sentence-transformer models or hit the
network are tagged `@pytest.mark.slow`. They are skipped in CI by default.
To run them locally:

```bash
uv run pytest tests/ -m slow
```

## Submitting changes

1. Open a pull request against `main`.
2. CI must be green (lint, format, types, and tests across all three Python
   versions) before it can merge.
3. A maintainer will review. Keep PRs focused: one logical change per PR makes
   review faster.
4. Update `CHANGELOG.md` with a summary of your change under `## Unreleased`.
