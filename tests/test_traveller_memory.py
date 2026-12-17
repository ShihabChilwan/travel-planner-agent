"""Tests for long-term traveller memory: saving, recalling and applying preferences.

The store tests need PostgreSQL and run in a private schema. The extraction model is
replaced by a stub, so no request is sent.
"""

import asyncio
from datetime import date

import pytest
from db_helpers import isolated_connection
from fakes import ScriptedModel, call
from langchain_core.messages import SystemMessage
from langgraph.store.postgres.aio import AsyncPostgresStore

from travel_planner.agent import build_agent, run_agent, system_prompt
from travel_planner.memory import (
    Preferences,
    extract_preferences,
    forget_traveller,
    learn_from_message,
    recall_preferences,
    save_preferences,
)
from travel_planner.tools import build_web_search


class StubExtractor:
    """Stands in for the model: always finds the given preferences."""

    def __init__(self, items: list[str]) -> None:
        self.items = items
        self.prompts: list[str] = []

    def with_structured_output(self, schema, method):
        assert schema is Preferences
        return self

    async def ainvoke(self, prompt: str) -> Preferences:
        self.prompts.append(prompt)
        return Preferences(items=self.items)


def with_store(database_url: str, scenario):
    async def run() -> object:
        async with isolated_connection(database_url, for_langgraph=True) as connection:
            store = AsyncPostgresStore(connection)
            await store.setup()
            return await scenario(store)

    return asyncio.run(run())


@pytest.mark.database
def test_preferences_are_saved_once_and_recalled(database_url: str) -> None:
    async def scenario(store):
        await save_preferences(store, "ana", ["vegetarian", "no red-eye flights"])
        await save_preferences(store, "ana", ["Vegetarian", "window seat"])
        return await recall_preferences(store, "ana"), await recall_preferences(store, "ben")

    ana, ben = with_store(database_url, scenario)
    assert ana == ["vegetarian", "no red-eye flights", "window seat"]
    assert ben == []  # each traveller has their own memory


@pytest.mark.database
def test_forgetting_a_traveller_clears_their_preferences(database_url: str) -> None:
    async def scenario(store):
        await save_preferences(store, "ana", ["vegetarian"])
        await forget_traveller(store, "ana")
        return await recall_preferences(store, "ana")

    assert with_store(database_url, scenario) == []


@pytest.mark.database
def test_learning_from_a_message_extracts_then_saves(database_url: str) -> None:
    extractor = StubExtractor(["needs step-free access"])

    async def scenario(store):
        message = "I use a wheelchair, so I need step-free access everywhere."
        await learn_from_message(store, "carla", message, extractor)
        return await recall_preferences(store, "carla")

    assert with_store(database_url, scenario) == ["needs step-free access"]
    assert "I use a wheelchair" in extractor.prompts[0]


def test_extraction_ignores_blank_items() -> None:
    items = asyncio.run(extract_preferences(StubExtractor(["vegetarian", "  "]), "m"))
    assert items == ["vegetarian"]


def test_saved_preferences_are_added_to_the_instructions() -> None:
    prompt = system_prompt(date(2026, 12, 18), ["vegetarian", "no red-eye flights"])
    assert "earlier conversations" in prompt
    assert "- vegetarian\n- no red-eye flights" in prompt
    assert "earlier conversations" not in system_prompt(date(2026, 12, 18))


def test_the_agent_plans_with_the_saved_preferences() -> None:
    plan = {"status": "needs_clarification", "summary": "When?", "questions": ["Dates?"]}
    model = ScriptedModel(replies=[call("TripPlan", plan)], bound=[], seen=[])
    agent = build_agent([build_web_search(lambda query: [])], model)
    asyncio.run(run_agent(agent, "3 days in Berlin", preferences=["vegetarian"]))
    instructions = next(m for m in model.seen[0] if isinstance(m, SystemMessage))
    assert "- vegetarian" in instructions.content
