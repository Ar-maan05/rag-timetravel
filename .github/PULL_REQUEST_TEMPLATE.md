## What does this change?

<!-- A short description of the change and why it's needed. -->

## Checklist

- [ ] Ran the checks locally: `uv run ruff check src/rag_timetravel/`, `uv run ruff format --check src/rag_timetravel/`, `uv run mypy src/rag_timetravel/`, `uv run pytest tests/ -m "not slow"`
- [ ] Added or updated tests for the change
- [ ] Updated `CHANGELOG.md` with a summary of the change
- [ ] For new event store backends: verified the suite still passes against the new backend
