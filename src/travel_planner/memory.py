"""Memory stored in PostgreSQL.

Conversation memory (short-term): LangGraph's checkpointer saves the graph's state
after every step, under a thread id. Running the agent again with the same thread id
continues that conversation, with its full history.

Traveller memory (long-term): LangGraph's store keeps each traveller's lasting
preferences, such as diet or accessibility needs, across all their conversations.
They are recalled before planning and updated from each new message.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres.aio import AsyncPostgresStore
from pydantic import BaseModel, Field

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


# ---------------------------------------------------------------- traveller memory


class Preferences(BaseModel):
    items: list[str] = Field(
        description=(
            "Lasting preferences for all future trips, each as a short phrase, such as "
            "'vegetarian' or 'needs step-free access'. Empty if there are none."
        )
    )


EXTRACTION_PROMPT = """Read the traveller's message and list their lasting preferences:
things that should apply to every future trip, such as diet, mobility or accessibility
needs, flight times, pace or accommodation style. Do not include anything that only
concerns this one trip, such as the city, dates or budget.

Message: {message}"""


@asynccontextmanager
async def traveller_memory(settings: Settings | None = None) -> AsyncIterator[AsyncPostgresStore]:
    """Provide the long-term store for the duration of one run. Creates its tables if needed."""
    connection = await connect_for_langgraph(settings)
    async with connection:
        store = AsyncPostgresStore(connection)
        await store.setup()
        yield store


def preferences_namespace(user_id: str) -> tuple[str, ...]:
    """Where one traveller's preferences are kept in the store."""
    return ("travellers", user_id)


async def recall_preferences(store: AsyncPostgresStore, user_id: str) -> list[str]:
    item = await store.aget(preferences_namespace(user_id), "preferences")
    if item is None:
        return []
    return item.value["items"]


async def save_preferences(
    store: AsyncPostgresStore, user_id: str, new_items: list[str]
) -> list[str]:
    """Add new preferences to the saved ones, without duplicates. Returns all of them."""
    saved = await recall_preferences(store, user_id)
    known = {item.lower() for item in saved}
    for item in new_items:
        if item.lower() not in known:
            saved.append(item)
            known.add(item.lower())
    await store.aput(preferences_namespace(user_id), "preferences", {"items": saved})
    return saved


async def forget_traveller(store: AsyncPostgresStore, user_id: str) -> None:
    await store.adelete(preferences_namespace(user_id), "preferences")


async def extract_preferences(model: BaseChatModel, message: str) -> list[str]:
    """Ask the model for the lasting preferences in one message."""
    extractor = model.with_structured_output(Preferences, method="function_calling")
    result = await extractor.ainvoke(EXTRACTION_PROMPT.format(message=message))
    if not isinstance(result, Preferences):
        return []
    return [item.strip() for item in result.items if item.strip()]


async def learn_from_message(
    store: AsyncPostgresStore, user_id: str, message: str, model: BaseChatModel
) -> list[str]:
    """Extract lasting preferences from a message and save them. Returns all saved ones."""
    new_items = await extract_preferences(model, message)
    return await save_preferences(store, user_id, new_items)
