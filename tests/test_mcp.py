"""
tests/test_mcp.py
~~~~~~~~~~~~~~~~~
Unit tests for the MCP server wrapper.

Skips automatically if the 'mcp' dependency is not installed.
"""

from __future__ import annotations

import pytest


async def test_mcp_server_creation(tmp_path):
    try:
        import mcp  # noqa: F401
    except ImportError:
        pytest.skip("mcp package is not installed")
        return

    from rag_timetravel.mcp.server import create_mcp_server

    mcp_server = create_mcp_server(str(tmp_path / "mcp_project"))
    assert mcp_server is not None
    assert mcp_server.name == "rag-timetravel"

    # Verify that the registered tools are correct
    tools = {t.name for t in await mcp_server.list_tools()}
    expected_tools = {"ingest", "query", "replay", "diff", "take_snapshot", "bisect"}
    assert expected_tools.issubset(tools)
