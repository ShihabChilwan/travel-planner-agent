"""The travel tools MCP server.

An MCP server is a separate program that offers tools through the Model Context Protocol.
Any MCP client (this project's agent, Claude Desktop, an IDE, the MCP Inspector) can list
the tools and call them, without knowing how they are implemented.

Start it with `uv run travel-planner-mcp`. It talks over standard input and output, so
it is normally started by a client rather than by hand.
"""

import asyncio

from mcp.server.fastmcp import FastMCP

from travel_planner.knowledge import CITY_GUIDE_DESCRIPTION, look_up_city_guide
from travel_planner.tools import WEB_SEARCH_DESCRIPTION, run_web_search
from travel_planner.weather import WEATHER_DESCRIPTION, get_weather

# Only warnings and errors are logged, so request logs do not clutter the terminal.
server = FastMCP("travel-planner", log_level="WARNING")


# Each tool runs its work in a background thread. A plain function would block the server
# while it waits for Tavily or Open-Meteo, so calls made at the same time would queue up
# and finish one after another.


@server.tool(description=WEB_SEARCH_DESCRIPTION)
async def web_search(query: str) -> str:
    return await asyncio.to_thread(run_web_search, query)


@server.tool(description=WEATHER_DESCRIPTION)
async def weather(city: str, start_date: str, end_date: str) -> str:
    return await asyncio.to_thread(get_weather, city, start_date, end_date)


@server.tool(description=CITY_GUIDE_DESCRIPTION)
async def city_guide(city: str, question: str) -> str:
    # Already async: the database and embedding requests do not block the server.
    return await look_up_city_guide(city, question)


def main() -> None:
    """Run the server over standard input and output."""
    server.run()


if __name__ == "__main__":
    main()
