"""Tests for conversation memory: a second message on the same thread continues the
first conversation. They need PostgreSQL, and run in a private schema."""

import asyncio

import pytest
from db_helpers import isolated_connection
from fakes import ScriptedModel, call
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from travel_planner.agent import build_agent, run_agent
from travel_planner.tools import build_web_search

pytestmark = pytest.mark.database

FIRST_PLAN = {"status": "needs_clarification", "summary": "Which month?", "questions": ["When?"]}
SECOND_PLAN = {"status": "needs_clarification", "summary": "May it is.", "questions": ["Budget?"]}


def two_messages(database_url: str, second_thread: str) -> ScriptedModel:
    """Send two messages: the first on thread 'trip-1', the second on `second_thread`."""
    model = ScriptedModel(
        replies=[call("TripPlan", FIRST_PLAN), call("TripPlan", SECOND_PLAN, n=2)],
        bound=[],
        seen=[],
    )

    async def scenario() -> None:
        async with isolated_connection(database_url, for_langgraph=True) as connection:
            checkpointer = AsyncPostgresSaver(connection)
            await checkpointer.setup()
            tools = [build_web_search(lambda query: [])]
            agent = build_agent(tools, model, checkpointer=checkpointer)
            await run_agent(agent, "4 days in Lisbon", thread_id="trip-1")
            await run_agent(agent, "In May, please", thread_id=second_thread)

    asyncio.run(scenario())
    return model


def test_same_thread_continues_the_conversation(database_url: str) -> None:
    model = two_messages(database_url, second_thread="trip-1")
    second_call = model.seen[1]
    human_texts = [m.content for m in second_call if isinstance(m, HumanMessage)]
    assert human_texts == ["4 days in Lisbon", "In May, please"]
    # The system prompt is only added once, at the start of the conversation.
    assert sum(isinstance(m, SystemMessage) for m in second_call) == 1


def test_another_thread_starts_fresh(database_url: str) -> None:
    model = two_messages(database_url, second_thread="trip-2")
    human_texts = [m.content for m in model.seen[1] if isinstance(m, HumanMessage)]
    assert human_texts == ["In May, please"]
