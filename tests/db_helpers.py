"""A private schema per database test, so tests never touch real data.

The schema is created for the test, put first on the search path, and dropped
afterwards with everything in it. The vector type stays visible from `public`.
"""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import psycopg
from pgvector.psycopg import register_vector_async


@asynccontextmanager
async def isolated_connection(url: str) -> AsyncIterator[psycopg.AsyncConnection]:
    schema = f"test_{uuid.uuid4().hex[:12]}"
    connection = await psycopg.AsyncConnection.connect(url, autocommit=True)
    async with connection:
        await register_vector_async(connection)
        await connection.execute(f"CREATE SCHEMA {schema}")
        await connection.execute(f"SET search_path TO {schema}, public")
        try:
            yield connection
        finally:
            await connection.execute(f"DROP SCHEMA {schema} CASCADE")
