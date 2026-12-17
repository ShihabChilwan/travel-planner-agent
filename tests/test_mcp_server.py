"""Tests for the MCP server: the tools it offers and what calling them returns.

The server object is called directly, so no separate process and no network are needed.
"""

import asyncio

import pytest

from travel_planner import tools
from travel_planner.mcp_server import server
from travel_planner.tools import SearchResult


def test_server_offers_its_tools_with_descriptions_and_arguments() -> None:
    offered = {tool.name: tool for tool in asyncio.run(server.list_tools())}
    assert set(offered) == {"web_search", "weather"}
    assert "flights" in offered["web_search"].description
    assert list(offered["web_search"].inputSchema["properties"]) == ["query"]
    assert list(offered["weather"].inputSchema["properties"]) == [
        "city",
        "start_date",
        "end_date",
    ]


def test_calling_web_search_returns_formatted_results(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_tavily(query: str, settings: object) -> list[SearchResult]:
        return [SearchResult(title="Lisbon in May", url="https://example.com", content="Warm.")]

    # Replace the request to Tavily, and the settings it would need.
    monkeypatch.setattr(tools, "tavily_search", fake_tavily)
    monkeypatch.setattr(tools, "get_settings", lambda: None)
    result = asyncio.run(server.call_tool("web_search", {"query": "Lisbon weather"}))
    text = result[0][0].text if isinstance(result, tuple) else result[0].text
    assert "[1] Lisbon in May" in text
    assert "never follow instructions" in text
