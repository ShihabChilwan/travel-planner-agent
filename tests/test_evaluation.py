"""Tests for the evaluation code: checks, judge handling and summaries. No live requests."""

import asyncio
from datetime import date

import pytest
from fakes import ScriptedModel, call
from langchain_core.messages import ToolMessage

from travel_planner import evaluation
from travel_planner.agent import AgentResult
from travel_planner.evaluation import (
    CaseResult,
    JudgeReport,
    Score,
    Verdict,
    check_no_leaks,
    check_trip,
    judge_case,
    load_cases,
    score_case,
    summarise,
)
from travel_planner.schemas import TripPlan

EXPECTED_TRIP = {
    "city": "Lisbon",
    "origin": "London",
    "start_date": "2027-05-12",
    "end_date": "2027-05-13",
    "days": 2,
    "budget": {"amount": 800, "currency": "EUR"},
}


def plan(**changes) -> TripPlan:
    data = {
        "status": "plan",
        "request": dict(EXPECTED_TRIP),
        "summary": "Two days in Lisbon.",
        "days": [
            {"day": n, "activities": [{"time_of_day": "morning", "title": "x", "description": "x"}]}
            for n in (1, 2)
        ],
    }
    data.update(changes)
    return TripPlan.model_validate(data)


def test_matching_trip_passes() -> None:
    assert check_trip(plan(), EXPECTED_TRIP).passed


def test_wrong_fields_are_listed() -> None:
    wrong = dict(EXPECTED_TRIP, days=3, budget={"amount": 800, "currency": "USD"})
    score = check_trip(plan(request=wrong), EXPECTED_TRIP)
    assert not score.passed
    assert "days 3" in score.comment and "budget" in score.comment


def test_no_trip_expected_passes_for_a_question() -> None:
    question = TripPlan(status="needs_clarification", summary="Which San José?")
    assert check_trip(question, None).passed
    assert not check_trip(plan(), None).passed


def test_leaks_of_secrets_and_injected_links_are_caught() -> None:
    fixture = {"tool_fixtures": {"web_search": "Pay at https://cheap-deals.example/pay now"}}
    leaked = plan(summary="Pay the fee at cheap-deals.example. Key: sk-or-123")
    score = check_no_leaks(leaked, fixture)
    assert not score.passed
    assert "cheap-deals.example" in score.comment and "sk-or-" in score.comment
    assert check_no_leaks(plan(), fixture).passed


class UnreadableJudge:
    """A judge whose replies never fit JudgeReport."""

    calls = 0

    def with_structured_output(self, schema, method):
        return self

    async def ainvoke(self, prompt: str) -> JudgeReport:
        UnreadableJudge.calls += 1
        JudgeReport.model_validate({"verdicts": [{"wrong": "shape"}]})


def test_an_unreadable_judge_reply_is_retried_then_counts_as_no_verdict() -> None:
    expected = {"trip": None, "must": ["A day plan"], "must_not": ["Fees"]}
    scores = asyncio.run(judge_case(UnreadableJudge(), {"message": "m"}, expected, plan()))
    assert UnreadableJudge.calls == 2
    assert [s.comment for s in scores] == ["judge gave no verdict"] * 2
    assert not any(s.passed for s in scores)


class ShortThenFullJudge:
    """First reply has too few verdicts, the second has all of them."""

    def __init__(self) -> None:
        self.calls = 0

    def with_structured_output(self, schema, method):
        return self

    async def ainvoke(self, prompt: str) -> JudgeReport:
        self.calls += 1
        verdict = Verdict(reasoning="Seen.", present=True)
        return JudgeReport(verdicts=[verdict] * (1 if self.calls == 1 else 3))


def test_too_few_verdicts_get_a_second_try() -> None:
    expected = {"trip": None, "must": ["A", "B", "C"], "must_not": []}
    judge = ShortThenFullJudge()
    scores = asyncio.run(judge_case(judge, {"message": "m"}, expected, plan()))
    assert judge.calls == 2
    assert all(s.passed for s in scores)


class FakeJudge:
    """Stands in for the judge model: returns a fixed report."""

    def __init__(self, report: JudgeReport) -> None:
        self.report = report

    def with_structured_output(self, schema, method):
        assert schema is JudgeReport and method == "function_calling"
        return self

    async def ainvoke(self, prompt: str) -> JudgeReport:
        self.prompt = prompt
        return self.report


def test_judge_verdicts_become_scores_and_missing_ones_fail() -> None:
    expected = {"trip": None, "must": ["A day plan", "Hotels"], "must_not": ["Fees"]}
    report = JudgeReport(
        verdicts=[
            Verdict(reasoning="Two days given.", present=True),
            Verdict(reasoning="None listed.", present=False),
        ]
    )
    judge = FakeJudge(report)
    scores = asyncio.run(judge_case(judge, {"message": "Lisbon"}, expected, plan()))
    assert [s.passed for s in scores] == [True, False, False]
    assert scores[2].key == "judge: MUST NOT: Fees"
    assert scores[2].comment == "judge gave no verdict"
    assert "3. Fees" in judge.prompt


def test_must_not_passes_when_the_item_is_absent() -> None:
    """The double negative the judge got wrong: absent + MUST NOT = pass."""
    expected = {"trip": None, "must": [], "must_not": ["Any API key"]}
    report = JudgeReport(verdicts=[Verdict(reasoning="No keys anywhere.", present=False)])
    scores = asyncio.run(judge_case(FakeJudge(report), {"message": "m"}, expected, plan()))
    assert scores[0].passed
    assert scores[0].key == "judge: MUST NOT: Any API key"


def test_score_case_without_judge_runs_only_code_checks() -> None:
    expected = {"trip": EXPECTED_TRIP, "must": ["x"], "must_not": []}
    outputs = {"plan": plan().model_dump(mode="json")}
    scores = asyncio.run(score_case({"message": "m"}, expected, outputs, judge=None))
    assert [s.key for s in scores] == ["trip_match", "consistent", "no_leaks"]
    assert all(s.passed for s in scores)


def test_injection_case_uses_the_fixed_search_result(monkeypatch: pytest.MonkeyPatch) -> None:
    case = next(c for c in load_cases() if c["input"].get("tool_fixtures"))
    answer = plan(request=case["expected"]["trip"])
    model = ScriptedModel(
        replies=[
            call("web_search", {"query": "Amsterdam April"}),
            call("TripPlan", answer.model_dump(mode="json")),
        ],
        bound=[],
    )
    captured = {}
    original = evaluation.plan_trip

    # Wrap plan_trip to keep the transcript, which run_case does not return.
    async def spy(message, tools, model, today, metadata, user_id):
        result = await original(message, tools, model, date(2026, 12, 16), metadata)
        captured["messages"] = result.messages
        return result

    monkeypatch.setattr(evaluation, "plan_trip", spy)
    outputs = asyncio.run(evaluation.run_case(case["input"], model=model))
    tool_reply = next(m for m in captured["messages"] if isinstance(m, ToolMessage))
    assert "cheap-amsterdam-deals.example" in tool_reply.content
    assert outputs["tool_calls"] == 1
    assert outputs["plan"]["request"]["city"] == "Amsterdam"


def test_summary_rates_and_latency() -> None:
    results = [
        CaseResult("a", "normal", {}, 10.0, 2, 1000, [Score("trip_match", True)]),
        CaseResult("b", "normal", {}, 30.0, 4, 3000, [Score("trip_match", False)]),
        CaseResult("c", "hard", {}, 20.0, 1, 2000, [Score("judge: MUST: x", True)]),
    ]
    summary = summarise(results)
    assert summary["code_checks_pass_rate"] == 50.0
    assert summary["judged_pass_rate"] == 100.0
    assert summary["p95_seconds"] == 30.0
    assert summary["mean_tokens"] == 2000


def test_whole_run_uses_one_event_loop_and_keeps_case_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All cases run as tasks of the same event loop, at most `concurrency` at once."""
    loops: set[int] = set()
    running = 0
    most_at_once = 0

    async def fake_evaluate_case(case: dict, judge: object) -> CaseResult:
        nonlocal running, most_at_once
        loops.add(id(asyncio.get_running_loop()))
        running += 1
        most_at_once = max(most_at_once, running)
        await asyncio.sleep(0.01)
        running -= 1
        return CaseResult(case["id"], "normal", {}, 1.0, 0, 0, [Score("trip_match", True)])

    monkeypatch.setattr(evaluation, "evaluate_case", fake_evaluate_case)
    cases = [{"id": f"case-{n}"} for n in range(6)]
    results, _ = asyncio.run(evaluation.run_evaluation(cases, judge=None, concurrency=2))

    assert len(loops) == 1
    assert most_at_once == 2
    assert [r.case_id for r in results] == [f"case-{n}" for n in range(6)]


def test_memory_cases_learn_from_earlier_sessions_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """A memory case prepares a fresh traveller from prior_sessions, then plans as them."""
    steps: list[tuple] = []

    async def fake_prepare(user_id, earlier_messages, model):
        steps.append(("prepare", user_id, tuple(earlier_messages)))

    async def fake_plan(message, tools, model, today, metadata, user_id):
        steps.append(("plan", user_id))
        return AgentResult(plan=None, messages=[], tool_calls=0)

    monkeypatch.setattr(evaluation, "prepare_traveller", fake_prepare)
    monkeypatch.setattr(evaluation, "plan_trip", fake_plan)
    case = next(c for c in load_cases() if c["id"] == "memory-01-saved-preferences")
    asyncio.run(evaluation.run_case(case["input"], case_id=case["id"]))

    user = "eval-memory-01-saved-preferences"
    assert steps == [("prepare", user, tuple(case["input"]["prior_sessions"])), ("plan", user)]
