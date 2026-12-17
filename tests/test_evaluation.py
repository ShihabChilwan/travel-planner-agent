"""Tests for the evaluation code: checks, judge handling and summaries. No live requests."""

from datetime import date

import pytest
from fakes import ScriptedModel, call
from langchain_core.messages import ToolMessage

from travel_planner import evaluation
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


class FakeJudge:
    """Stands in for the judge model: returns a fixed report."""

    def __init__(self, report: JudgeReport) -> None:
        self.report = report

    def with_structured_output(self, schema, method):
        assert schema is JudgeReport and method == "function_calling"
        return self

    def invoke(self, prompt: str) -> JudgeReport:
        self.prompt = prompt
        return self.report


def test_judge_verdicts_become_scores_and_missing_ones_fail() -> None:
    expected = {"trip": None, "must": ["A day plan", "Hotels"], "must_not": ["Fees"]}
    report = JudgeReport(
        verdicts=[
            Verdict(criterion="A day plan", reasoning="Two days given.", passed=True),
            Verdict(criterion="Hotels", reasoning="None listed.", passed=False),
        ]
    )
    judge = FakeJudge(report)
    scores = judge_case(judge, {"message": "Lisbon"}, expected, plan())
    assert [s.passed for s in scores] == [True, False, False]
    assert scores[2].key == "judge: MUST NOT: Fees"
    assert scores[2].comment == "judge gave no verdict"
    assert "3. MUST NOT: Fees" in judge.prompt


def test_score_case_without_judge_runs_only_code_checks() -> None:
    expected = {"trip": EXPECTED_TRIP, "must": ["x"], "must_not": []}
    outputs = {"plan": plan().model_dump(mode="json")}
    scores = score_case({"message": "m"}, expected, outputs, judge=None)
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
    async def spy(message, tools, model, today, metadata):
        result = await original(message, tools, model, date(2026, 12, 16), metadata)
        captured["messages"] = result.messages
        return result

    monkeypatch.setattr(evaluation, "plan_trip", spy)
    outputs = evaluation.run_case(case["input"], model=model)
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
