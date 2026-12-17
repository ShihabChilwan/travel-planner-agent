"""Memory stored in PostgreSQL.

Conversation memory (short-term): LangGraph's checkpointer saves the graph's state
after every step, under a thread id. Running the agent again with the same thread id
continues that conversation, with its full history.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from travel_planner.config import Settings
from travel_planner.database import connect_for_langgraph


@asynccontextmanager
async def conversation_memory(
    settings: Settings | None = None,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Provide a checkpointer for the duration of one run. Creates its tables if needed."""
    connection = await connect_for_langgraph(settings)
    async with connection:
        checkpointer = AsyncPostgresSaver(connection)
        await checkpointer.setup()
        yield checkpointer
