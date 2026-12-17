"""The city guide knowledge base: chunks and their vectors in PostgreSQL (pgvector).

Ingesting a city: download its guide, split it into chunks, turn each chunk into a
vector with an embedding model, and store both. Searching: turn the question into a
vector and return the chunks whose vectors are closest to it.
"""

from dataclasses import dataclass

import psycopg
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from travel_planner.config import Settings, get_settings
from travel_planner.wikivoyage import LICENSE, Chunk, fetch_guide, make_chunks

TABLE = "city_guide_chunks"
RESULTS = 4

# The cities in the evaluation dataset, ingested by default.
DEFAULT_CITIES = [
    "Lisbon", "Tokyo", "New York City", "Barcelona", "Istanbul", "Bangkok",
    "Cape Town", "Mexico City", "Prague", "Seoul", "Marrakech", "Sydney",
    "Zurich", "Rome", "Berlin", "Amsterdam",
]  # fmt: skip


@dataclass
class Hit:
    section: str
    url: str
    content: str
    distance: float


def get_embeddings(settings: Settings | None = None) -> OpenAIEmbeddings:
    """The embedding model, through OpenRouter's embeddings endpoint."""
    settings = settings or get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        dimensions=settings.embedding_dimensions,
        # Token counting is specific to OpenAI's own API; OpenRouter takes plain text.
        check_embedding_ctx_length=False,
    )


async def create_table(connection: psycopg.AsyncConnection, dimensions: int) -> None:
    """Create the chunks table and its indexes, if they do not exist yet."""
    await connection.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            id BIGSERIAL PRIMARY KEY,
            city TEXT NOT NULL,
            title TEXT NOT NULL,
            section TEXT NOT NULL,
            url TEXT NOT NULL,
            content TEXT NOT NULL,
            embedding vector({dimensions}) NOT NULL
        )
        """
    )
    # HNSW: an index that finds nearest vectors without comparing against every row.
    await connection.execute(
        f"CREATE INDEX IF NOT EXISTS {TABLE}_embedding ON {TABLE} "
        "USING hnsw (embedding vector_cosine_ops)"
    )
    await connection.execute(f"CREATE INDEX IF NOT EXISTS {TABLE}_city ON {TABLE} (lower(city))")


async def store_chunks(
    connection: psycopg.AsyncConnection, city: str, chunks: list[Chunk], vectors: list
) -> None:
    """Replace a city's chunks with new ones, in one transaction."""
    async with connection.transaction():
        await connection.execute(f"DELETE FROM {TABLE} WHERE lower(city) = lower(%s)", (city,))
        async with connection.cursor() as cursor:
            await cursor.executemany(
                f"INSERT INTO {TABLE} (city, title, section, url, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (chunk.city, chunk.title, chunk.section, chunk.url, chunk.content, vector)
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )


async def ingest_city(
    connection: psycopg.AsyncConnection, city: str, embeddings: Embeddings
) -> int:
    """Download, chunk, embed and store one city's guide. Returns the number of chunks."""
    title, text = fetch_guide(city)
    chunks = make_chunks(city, title, text)
    vectors = await embeddings.aembed_documents([chunk.content for chunk in chunks])
    await store_chunks(connection, city, chunks, [list(vector) for vector in vectors])
    return len(chunks)


async def search(
    connection: psycopg.AsyncConnection,
    embeddings: Embeddings,
    city: str,
    question: str,
    results: int = RESULTS,
) -> list[Hit]:
    """Find the chunks of a city's guide closest in meaning to the question.

    `<=>` is pgvector's cosine distance: 0 means the same direction, larger is less alike.
    """
    question_vector = await embeddings.aembed_query(question)
    rows = await (
        await connection.execute(
            f"SELECT section, url, content, embedding <=> %s::vector AS distance "
            f"FROM {TABLE} "
            "WHERE lower(city) = lower(%s) OR lower(title) = lower(%s) "
            "ORDER BY distance LIMIT %s",
            (list(question_vector), city, city, results),
        )
    ).fetchall()
    return [Hit(section, url, content, distance) for section, url, content, distance in rows]


def format_hits(city: str, hits: list[Hit]) -> str:
    """The text the model reads: the passages, each with its section and source."""
    if not hits:
        return (
            f"No city guide is loaded for {city!r}. Use web_search instead, or ask for the "
            "guide to be added with 'travel-planner ingest'."
        )
    lines = [f"From the Wikivoyage guide to {city} (licensed {LICENSE}; credit Wikivoyage):"]
    for number, hit in enumerate(hits, start=1):
        lines.append(f"\n[{number}] Section: {hit.section}\nURL: {hit.url}\n{hit.content}")
    return "\n".join(lines)
