"""Connecting to PostgreSQL with pgvector.

One database holds three kinds of data:

- city guide chunks and their vectors, searched by the city guide tool (RAG);
- conversation checkpoints, so a conversation can continue (short-term memory);
- saved traveller preferences, recalled in later conversations (long-term memory).
"""

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row

from travel_planner.config import Settings, get_settings

START_HINT = "Start it with 'docker compose up -d' and check DATABASE_URL."


class DatabaseUnavailableError(RuntimeError):
    """The database could not be reached."""


def database_url(settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    return settings.database_url.get_secret_value()


async def connect(settings: Settings | None = None) -> psycopg.AsyncConnection:
    """Open a connection that understands pgvector's vector type."""
    try:
        connection = await psycopg.AsyncConnection.connect(
            database_url(settings), autocommit=True, connect_timeout=5
        )
    except psycopg.OperationalError as error:
        raise DatabaseUnavailableError(f"The database is not reachable. {START_HINT}") from error
    await register_vector_async(connection)
    return connection


async def connect_for_langgraph(settings: Settings | None = None) -> psycopg.AsyncConnection:
    """Open a connection in the form LangGraph's Postgres checkpointer and store expect:
    rows as dictionaries, and no prepared statements."""
    try:
        return await psycopg.AsyncConnection.connect(
            database_url(settings),
            autocommit=True,
            prepare_threshold=0,
            row_factory=dict_row,
            connect_timeout=5,
        )
    except psycopg.OperationalError as error:
        raise DatabaseUnavailableError(f"The database is not reachable. {START_HINT}") from error
