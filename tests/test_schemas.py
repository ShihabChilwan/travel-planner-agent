"""Tests for the trip plan schema and its consistency checks."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from travel_planner.schemas import TripPlan, TripRequest, consistency_problems

DATASET = Path(__file__).parents[1] / "evals" / "datasets" / "trip_requests.json"


def lisbon_plan(**changes: object) -> TripPlan:
    """A small valid plan: 2 days in Lisbon within a €800 budget."""
    data = {
        "status": "plan",
        "request": {
            "city": "Lisbon",
            "origin": "London",
            "start_date": "2027-05-12",
            "end_date": "2027-05-13",
            "days": 2,
            "budget": {"amount": 800, "currency": "EUR"},
        },
        "summary": "Two relaxed days in Lisbon.",
        "days": [
            {"day": n, "activities": [{"time_of_day": "morning", "title": t, "description": t}]}
            for n, t in ((1, "Alfama walk"), (2, "Belém"))
        ],
        "costs": [
            {"category": "flights", "estimate": {"amount": 200, "currency": "EUR"}},
            {"category": "accommodation", "estimate": {"amount": 300, "currency": "EUR"}},
        ],
        "total_cost": {"amount": 500, "currency": "EUR"},
    }
    data.update(changes)
    return TripPlan.model_validate(data)


def test_valid_plan_has_no_problems() -> None:
    assert consistency_problems(lisbon_plan()) == []


def test_every_expected_trip_in_the_eval_dataset_fits_the_schema() -> None:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    for case in cases:
        if case["expected"]["trip"] is not None:
            TripRequest.model_validate(case["expected"]["trip"])


def test_schema_sent_to_the_model_carries_field_descriptions() -> None:
    schema = json.dumps(TripPlan.model_json_schema())
    assert "ISO 4217 currency code" in schema
    assert "needs_clarification" in schema


@pytest.mark.parametrize("currency", ["eur", "EURO", "€"])
def test_currency_must_be_an_iso_code(currency: str) -> None:
    with pytest.raises(ValidationError):
        lisbon_plan(total_cost={"amount": 500, "currency": currency})


def test_wrong_day_count_is_reported() -> None:
    plan = lisbon_plan(days=lisbon_plan().days[:1])
    assert consistency_problems(plan) == ["plan has 1 days, but the trip has 2"]


def test_days_that_contradict_the_dates_are_reported() -> None:
    request = lisbon_plan().request.model_copy(update={"days": 3})
    assert "days is 3, but the dates cover 2" in consistency_problems(lisbon_plan(request=request))


def test_total_that_does_not_match_the_cost_lines_is_reported() -> None:
    plan = lisbon_plan(total_cost={"amount": 900, "currency": "EUR"})
    problems = consistency_problems(plan)
    assert "cost lines add up to 500, but total_cost is 900" in problems


def test_plan_over_budget_must_say_so() -> None:
    costs = [{"category": "flights", "estimate": {"amount": 1000, "currency": "EUR"}}]
    plan = lisbon_plan(costs=costs, total_cost={"amount": 1000, "currency": "EUR"})
    assert any("exceeds the budget" in p for p in consistency_problems(plan))
    over = lisbon_plan(status="over_budget", costs=costs, total_cost=plan.total_cost)
    assert consistency_problems(over) == []


def test_clarification_needs_no_itinerary() -> None:
    plan = TripPlan(
        status="needs_clarification",
        summary="Which San José do you mean?",
        questions=["Costa Rica or California?"],
    )
    assert consistency_problems(plan) == []


def test_plan_without_trip_details_is_reported() -> None:
    plan = lisbon_plan(request=None)
    assert "status is plan, but the trip details (request) are missing" in consistency_problems(
        plan
    )
