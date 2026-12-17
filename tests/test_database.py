"""Tests for the database connection. They need PostgreSQL with pgvector."""

import asyncio

import pytest

from travel_planner.checks import check_database
from travel_planner.config import Settings
from travel_planner.database import DatabaseUnavailableError, connect

pytestmark = pytest.mark.database


def settings_for(url: str) -> Settings:
    return Settings(
        _env_file=None,
        openrouter_api_key="test-openrouter-key",
        llm_model="provider/model-name",
        tavily_api_key="test-tavily-key",
        database_url=url,
    )


def test_connection_understands_vectors(database_url: str) -> None:
    async def round_trip() -> list[float]:
        connection = await connect(settings_for(database_url))
        async with connection:
            row = await (await connection.execute("SELECT '[1,2,3]'::vector")).fetchone()
        return row[0].to_list()

    assert asyncio.run(round_trip()) == [1.0, 2.0, 3.0]


def test_check_reports_postgres_and_pgvector(database_url: str) -> None:
    result = check_database(settings_for(database_url))
    assert result.ok is True
    assert "with pgvector" in result.detail


def test_unreachable_database_gives_a_clear_error() -> None:
    unreachable = settings_for("postgresql://nobody:x@localhost:1/none")
    with pytest.raises(DatabaseUnavailableError, match="docker compose up -d"):
        asyncio.run(connect(unreachable))
