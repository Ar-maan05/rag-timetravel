"""Shared file-walking helpers for ingestion."""

from __future__ import annotations

from pathlib import Path


def collect_text_files(path: str | Path, recursive: bool = False) -> list[Path]:
    """Collect .txt and .md files from a file or directory."""
    p = Path(path)
    if p.is_file():
        return [p]

    if not p.is_dir():
        return []

    if recursive:
        files = list(p.glob("**/*.txt")) + list(p.glob("**/*.md"))
    else:
        files = list(p.glob("*.txt")) + list(p.glob("*.md"))
    return sorted(files)
