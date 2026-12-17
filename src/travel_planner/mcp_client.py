"""Connecting the agent to the travel tools MCP server.

The agent does not define its tools itself: it starts the MCP server as a separate
process, asks it which tools it offers, and receives them as LangChain tools. Calling one
of those tools sends the request to the server and waits for its answer.
"""

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

SERVER_NAME = "travel"


def server_connection() -> dict:
    """How to start the server: this Python, running the server module, over stdio.

    The server receives this process's environment, so it sees the same API keys.
    """
    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "travel_planner.mcp_server"],
        "env": dict(os.environ),
    }


@asynccontextmanager
async def mcp_tools() -> AsyncIterator[list[BaseTool]]:
    """Start the server, keep one session open, and provide its tools.

    The server process stops when the `async with` block ends.
    """
    client = MultiServerMCPClient({SERVER_NAME: server_connection()})
    async with client.session(SERVER_NAME) as session:
        yield await load_mcp_tools(session)
