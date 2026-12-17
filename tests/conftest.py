"""Shared test setup.

Tests marked `database` need a running PostgreSQL with pgvector: the one from
docker-compose locally, or the service container in CI. Without one they are skipped,
so the rest of the suite still runs anywhere.
"""

import os

import psycopg
import pytest

DEFAULT_URL = "postgresql://travel:travel@localhost:5432/travel_planner"


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.environ.get("DATABASE_URL", DEFAULT_URL)
    try:
        with psycopg.connect(url, connect_timeout=2, autocommit=True) as connection:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg.OperationalError:
        pytest.skip("no PostgreSQL available (start it with 'docker compose up -d')")
    return url
