"""Tests for the knowledge base: storing chunks and searching them by meaning.

They need PostgreSQL with pgvector, and run in a private schema. Embeddings come from
a fake that hashes the text: the same text always gets the same vector, so searching for a
chunk's exact text must find that chunk first.
"""

import asyncio

import pytest
from db_helpers import isolated_connection
from fakes import HashEmbeddings

from travel_planner import knowledge
from travel_planner.database import DatabaseUnavailableError
from travel_planner.knowledge import Hit, create_table, format_hits, search, store_chunks
from travel_planner.wikivoyage import Chunk

pytestmark = pytest.mark.database
DIMENSIONS = 16


def chunk(city: str, section: str, text: str) -> Chunk:
    return Chunk(city, city, section, f"https://en.wikivoyage.org/wiki/{city}", text)


CHUNKS = [
    chunk("Lisbon", "Eat", "Lisbon, Eat: grilled sardines in Alfama"),
    chunk("Lisbon", "Get around", "Lisbon, Get around: tram 28 and the metro"),
    chunk("Rome", "Eat", "Rome, Eat: carbonara in Testaccio"),
]


def run_with_store(database_url: str, test) -> object:
    """Create the table in a private schema, store CHUNKS, then run `test`."""
    embeddings = HashEmbeddings(size=DIMENSIONS)

    async def scenario() -> object:
        async with isolated_connection(database_url) as connection:
            await create_table(connection, DIMENSIONS)
            for city in ("Lisbon", "Rome"):
                city_chunks = [c for c in CHUNKS if c.city == city]
                vectors = embeddings.embed_documents([c.content for c in city_chunks])
                await store_chunks(connection, city, city_chunks, vectors)
            return await test(connection, embeddings)

    return asyncio.run(scenario())


def test_search_finds_the_closest_chunk_first(database_url: str) -> None:
    async def test(connection, embeddings):
        return await search(connection, embeddings, "Lisbon", CHUNKS[1].content)

    hits = run_with_store(database_url, test)
    assert hits[0].section == "Get around"
    assert hits[0].distance == pytest.approx(0, abs=1e-6)


def test_search_only_returns_the_requested_city(database_url: str) -> None:
    async def test(connection, embeddings):
        return await search(connection, embeddings, "rome", "where to eat")

    hits = run_with_store(database_url, test)
    assert [hit.content for hit in hits] == ["Rome, Eat: carbonara in Testaccio"]


def test_storing_a_city_again_replaces_its_chunks(database_url: str) -> None:
    async def test(connection, embeddings):
        newer = [chunk("Lisbon", "See", "Lisbon, See: Belém tower")]
        await store_chunks(connection, "Lisbon", newer, embeddings.embed_documents(["x"]))
        rows = await (
            await connection.execute(
                f"SELECT count(*) FROM {knowledge.TABLE} WHERE city = 'Lisbon'"
            )
        ).fetchone()
        return rows[0]

    assert run_with_store(database_url, test) == 1


def test_results_credit_wikivoyage_with_each_source() -> None:
    hits = [Hit("Eat", "https://en.wikivoyage.org/wiki/Lisbon", "Lisbon, Eat: sardines", 0.1)]
    text = format_hits("Lisbon", hits)
    assert "Wikivoyage guide to Lisbon (licensed CC BY-SA 4.0" in text
    assert "URL: https://en.wikivoyage.org/wiki/Lisbon" in text


def test_no_guide_suggests_web_search() -> None:
    assert "Use web_search instead" in format_hits("Atlantis", [])


def test_lookup_without_a_database_suggests_web_search(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unreachable(settings):
        raise DatabaseUnavailableError("down")

    monkeypatch.setattr(knowledge, "connect", unreachable)
    text = asyncio.run(knowledge.look_up_city_guide("Lisbon", "where to eat", settings=object()))
    assert text == "The city guides are not available right now. Use web_search instead."


def test_lookup_before_any_ingest_says_no_guide(database_url: str, monkeypatch) -> None:
    """With an empty schema the table does not exist yet; that reads as 'no guide'."""

    async def scenario() -> str:
        async with isolated_connection(database_url) as connection:

            async def same_connection(settings):
                return _NonClosing(connection)

            monkeypatch.setattr(knowledge, "connect", same_connection)
            monkeypatch.setattr(knowledge, "get_embeddings", lambda s: HashEmbeddings(DIMENSIONS))
            return await knowledge.look_up_city_guide("Lisbon", "food", settings=object())

    assert "No city guide is loaded for 'Lisbon'" in asyncio.run(scenario())


class _NonClosing:
    """Wraps the test's connection so look_up_city_guide's `async with` leaves it open."""

    def __init__(self, connection) -> None:
        self.connection = connection

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc) -> None: ...

    async def execute(self, *args, **kwargs):
        return await self.connection.execute(*args, **kwargs)
