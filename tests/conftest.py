"""Shared test setup.

Tests marked `database` need a running PostgreSQL with pgvector: the one from
docker-compose locally, or the service container in CI. Without one they are skipped,
so the rest of the suite still runs anywhere.
"""

import os

import psycopg
import pytest
from dotenv import dotenv_values

DEFAULT_URL = "postgresql://travel:travel@localhost:5432/travel_planner"


def configured_database_url() -> str:
    """Find the database the same way the application does: environment, then .env."""
    if "DATABASE_URL" in os.environ:
        return os.environ["DATABASE_URL"]
    from_env_file = dotenv_values(".env").get("DATABASE_URL")
    if from_env_file:
        return from_env_file
    return DEFAULT_URL


@pytest.fixture(scope="session")
def database_url() -> str:
    url = configured_database_url()
    try:
        with psycopg.connect(url, connect_timeout=2, autocommit=True) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg.OperationalError as error:
        # Name the address and the reason, so a skip can be told apart from a wrong address.
        address = psycopg.conninfo.conninfo_to_dict(url)
        where = f"{address.get('host')}:{address.get('port', 5432)}"
        reason = str(error).strip().splitlines()[-1]
        pytest.skip(f"no PostgreSQL at {where} ({reason}); start it with 'docker compose up -d'")
    return url
