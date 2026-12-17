"""Integration tests: the MCP server runs as a real separate process, as in production.

They check the connection itself: starting the server, listing its tools, calling one,
and running the whole agent with the server's tools. No request leaves the machine: the
weather call uses past dates, which the tool answers without looking anything up.
"""

import asyncio

import pytest
from fakes import ScriptedModel, call
from langchain_core.messages import ToolMessage

from travel_planner.agent import plan_trip
from travel_planner.mcp_client import mcp_tools, server_environment

PAST_DATES = {"city": "Lisbon", "start_date": "2025-03-10", "end_date": "2025-03-12"}
CLARIFY = {"status": "needs_clarification", "summary": "Those dates have passed."}


def test_the_server_process_offers_its_tools() -> None:
    async def list_tool_names() -> list[str]:
        async with mcp_tools() as tools:
            return sorted(tool.name for tool in tools)

    assert asyncio.run(list_tool_names()) == ["city_guide", "weather", "web_search"]


def test_a_tool_call_reaches_the_server_and_returns_its_answer() -> None:
    async def call_weather() -> object:
        async with mcp_tools() as tools:
            weather = next(tool for tool in tools if tool.name == "weather")
            return await weather.ainvoke(PAST_DATES)

    result = asyncio.run(call_weather())
    assert "in the past" in str(result)


def test_the_agent_runs_with_the_server_tools() -> None:
    model = ScriptedModel(
        replies=[call("weather", PAST_DATES), call("TripPlan", CLARIFY, n=2)], bound=[]
    )
    result = asyncio.run(plan_trip("3 days in Lisbon in March 2025", model=model))

    assert result.plan is not None
    assert result.tool_calls == 1
    assert model.bound[0] == ["web_search", "weather", "city_guide", "TripPlan"]
    tool_reply = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert tool_reply.content == "Those dates are in the past, so there is no weather to look up."


def test_the_server_gets_the_project_settings_but_not_the_whole_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    monkeypatch.setenv("PS1", "${unexpanded} prompt")
    environment = server_environment()
    assert environment["TAVILY_API_KEY"] == "test-tavily-key"
    assert "PATH" in environment
    assert "PS1" not in environment
