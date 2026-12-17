"""The travel tools MCP server.

An MCP server is a separate program that offers tools through the Model Context Protocol.
Any MCP client (this project's agent, Claude Desktop, an IDE, the MCP Inspector) can list
the tools and call them, without knowing how they are implemented.

Start it with `uv run travel-planner-mcp`. It talks over standard input and output, so
it is normally started by a client rather than by hand.
"""

from mcp.server.fastmcp import FastMCP

from travel_planner.tools import WEB_SEARCH_DESCRIPTION, run_web_search

server = FastMCP("travel-planner")


@server.tool(description=WEB_SEARCH_DESCRIPTION)
def web_search(query: str) -> str:
    return run_web_search(query)


def main() -> None:
    """Run the server over standard input and output."""
    server.run()


if __name__ == "__main__":
    main()
