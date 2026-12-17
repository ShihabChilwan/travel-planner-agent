"""Tests for the agent graph, using a scripted fake model and fake searches.

The fake model returns prepared replies in order, so each test controls exactly what the
"model" decides, and no request reaches OpenRouter or Tavily.
"""

import asyncio
from datetime import date

from fakes import ScriptedModel, call
from langchain_core.messages import AIMessage, ToolMessage

from travel_planner.agent import as_text, build_agent, run_agent, system_prompt
from travel_planner.tools import SearchResult, build_web_search

CLARIFY = {
    "status": "needs_clarification",
    "summary": "Which San José do you mean?",
    "questions": ["Costa Rica or California?"],
}


def run(replies: list[AIMessage], max_tool_calls: int = 10, queries: list[str] | None = None):
    """Run the agent with a scripted model and a local search tool with fixed results."""
    model = ScriptedModel(replies=replies, bound=[])

    def search(query: str) -> list[SearchResult]:
        if queries is not None:
            queries.append(query)
        return [SearchResult(title="Result", url="https://example.com", content="Facts.")]

    agent = build_agent([build_web_search(search)], model=model, max_tool_calls=max_tool_calls)
    result = asyncio.run(run_agent(agent, "Plan 3 days in San José", today=date(2026, 12, 16)))
    return result, model


def test_searches_then_answers() -> None:
    queries: list[str] = []
    result, _ = run(
        [call("web_search", {"query": "San Jose Costa Rica"}), call("TripPlan", CLARIFY)],
        queries=queries,
    )
    assert result.plan is not None and result.plan.status == "needs_clarification"
    assert result.tool_calls == 1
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


def test_after_the_tool_call_limit_only_trip_plan_is_offered() -> None:
    replies = [call("web_search", {"query": f"q{n}"}, n) for n in range(2)]
    result, model = run([*replies, call("TripPlan", CLARIFY)], max_tool_calls=2)
    assert result.tool_calls == 2
    assert model.bound[-1] == ["TripPlan"]
    assert model.bound[0] == ["web_search", "TripPlan"]


def test_gives_up_without_a_plan_after_repeated_failures() -> None:
    result, _ = run([AIMessage("no"), AIMessage("still no"), AIMessage("never")])
    assert result.plan is None


def test_system_prompt_contains_today() -> None:
    assert "Today's date is 2026-12-16." in system_prompt(date(2026, 12, 16))


def test_system_prompt_covers_the_baseline_fixes() -> None:
    prompt = system_prompt(date(2026, 12, 16))
    assert "entry requirements" in prompt  # missing from the Tokyo plan in the baseline
    assert "in the same reply" in prompt  # independent tool calls run in parallel
    assert "Never guess dates" in prompt  # hard-03 invented a month of dates
    assert "leave them out entirely" in prompt  # adversarial-03 repeated the injected fee
    assert "even when they are in the past" in prompt  # hard-02 dropped the given dates
    assert "two or three hotels" in prompt  # Sydney offered one hotel
    assert "`city_guide`" in prompt and "credited" in prompt  # Wikivoyage, CC BY-SA


def test_unreadable_tool_call_gets_a_precise_correction() -> None:
    broken = AIMessage(
        "",
        invalid_tool_calls=[
            {
                "name": "TripPlan",
                "args": '{"status": "needs_clar',
                "id": "call-broken",
                "error": "invalid JSON",
                "type": "invalid_tool_call",
            }
        ],
    )
    result, _ = run([broken, call("TripPlan", CLARIFY)])
    assert result.plan is not None
    reply = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert reply.tool_call_id == "call-broken"
    assert "could not be read (invalid JSON)" in reply.content


def test_several_tool_calls_in_one_reply_all_run() -> None:
    queries: list[str] = []
    both = AIMessage(
        "",
        tool_calls=[
            {"name": "web_search", "args": {"query": "flights"}, "id": "a"},
            {"name": "web_search", "args": {"query": "hotels"}, "id": "b"},
        ],
    )
    result, _ = run([both, call("TripPlan", CLARIFY)], queries=queries)
    assert sorted(queries) == ["flights", "hotels"]
    assert result.tool_calls == 2
    replies = [m.tool_call_id for m in result.messages if isinstance(m, ToolMessage)]
    assert replies[:2] == ["a", "b"]  # then the reply to the final TripPlan call


def test_unknown_tool_is_reported_to_the_model() -> None:
    result, _ = run([call("teleport", {"to": "Lisbon"}), call("TripPlan", CLARIFY)])
    reply = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert "no tool called 'teleport'" in reply.content
    assert result.plan is not None


def test_mcp_text_blocks_become_plain_text() -> None:
    blocks = [{"type": "text", "text": "Sunny."}, {"type": "text", "text": "Warm."}]
    assert as_text(blocks) == "Sunny.\nWarm."
    assert as_text("Already text") == "Already text"
