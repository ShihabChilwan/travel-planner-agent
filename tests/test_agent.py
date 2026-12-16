"""Tests for the agent graph, using a scripted fake model and fake searches.

The fake model returns prepared replies in order, so each test controls exactly what the
"model" decides, and no request reaches OpenRouter or Tavily.
"""

from datetime import date
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from travel_planner.agent import build_agent, plan_trip, system_prompt
from travel_planner.tools import SearchResult

CLARIFY = {
    "status": "needs_clarification",
    "summary": "Which San José do you mean?",
    "questions": ["Costa Rica or California?"],
}


class ScriptedModel(BaseChatModel):
    """Returns the scripted replies in order and records the tools bound for each call."""

    replies: list[AIMessage]
    bound: list[list[str]] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: list[Any], **kwargs: Any):
        names = [getattr(t, "name", None) or t.__name__ for t in tools]
        return _Bound(self, names)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        reply = self.replies[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


class _Bound:
    def __init__(self, model: ScriptedModel, names: list[str]) -> None:
        self.model, self.names = model, names

    def invoke(self, messages):
        self.model.bound.append(self.names)
        return self.model.invoke(messages)


def call(name: str, args: dict, n: int = 1) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}-{n}"}])


def run(replies: list[AIMessage], max_searches: int = 8, queries: list[str] | None = None):
    model = ScriptedModel(replies=replies, bound=[])

    def search(query: str) -> list[SearchResult]:
        if queries is not None:
            queries.append(query)
        return [SearchResult(title="Result", url="https://example.com", content="Facts.")]

    agent = build_agent(model=model, search=search, max_searches=max_searches)
    return plan_trip("Plan 3 days in San José", agent=agent, today=date(2026, 12, 16)), model


def test_searches_then_answers() -> None:
    queries: list[str] = []
    result, _ = run(
        [call("web_search", {"query": "San Jose Costa Rica"}), call("TripPlan", CLARIFY)],
        queries=queries,
    )
    assert result.plan is not None and result.plan.status == "needs_clarification"
    assert result.searches == 1
    assert queries == ["San Jose Costa Rica"]
    tool_reply = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert "URL: https://example.com" in tool_reply.content


def test_invalid_answer_gets_the_errors_and_a_second_chance() -> None:
    bad = {"status": "maybe", "summary": "?"}
    result, _ = run([call("TripPlan", bad), call("TripPlan", CLARIFY, n=2)])
    assert result.plan is not None
    feedback = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert "TripPlan was invalid" in feedback.content


def test_plain_text_reply_is_nudged_to_use_trip_plan() -> None:
    result, _ = run([AIMessage("Here is your trip..."), call("TripPlan", CLARIFY)])
    assert result.plan is not None
    assert any("Answer by calling the TripPlan tool" in str(m.content) for m in result.messages)


def test_after_the_search_limit_only_trip_plan_is_offered() -> None:
    replies = [call("web_search", {"query": f"q{n}"}, n) for n in range(2)]
    result, model = run([*replies, call("TripPlan", CLARIFY)], max_searches=2)
    assert result.searches == 2
    assert model.bound[-1] == ["TripPlan"]
    assert model.bound[0] == ["web_search", "TripPlan"]


def test_gives_up_without_a_plan_after_repeated_failures() -> None:
    result, _ = run([AIMessage("no"), AIMessage("still no"), AIMessage("never")])
    assert result.plan is None


def test_system_prompt_contains_today() -> None:
    assert "Today's date is 2026-12-16." in system_prompt(date(2026, 12, 16))
