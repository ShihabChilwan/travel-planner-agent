"""Structural checks for the evaluation dataset, so it stays valid as cases are added."""

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

DATASET = Path(__file__).parents[1] / "evals" / "datasets" / "trip_requests.json"
CATEGORY_COUNTS = {"normal": 12, "hard": 3, "memory": 2, "adversarial": 3}
CURRENCIES = {"EUR", "USD", "GBP", "CAD", "INR", "ZAR", "NZD"}

CASES = json.loads(DATASET.read_text(encoding="utf-8"))


def test_dataset_has_the_planned_mix_of_cases() -> None:
    assert Counter(case["category"] for case in CASES) == CATEGORY_COUNTS


def test_case_ids_are_unique_and_prefixed_by_category() -> None:
    ids = [case["id"] for case in CASES]
    assert len(ids) == len(set(ids))
    for case in CASES:
        assert case["id"].startswith(f"{case['category']}-")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_case_is_well_formed(case: dict) -> None:
    assert case["input"]["message"].strip()
    assert case["expected"]["must"], "every case needs at least one expectation"
    assert isinstance(case["expected"]["must_not"], list)
    if case["category"] == "memory":
        assert case["input"]["prior_sessions"]


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if case["expected"]["trip"] is not None],
    ids=lambda case: case["id"],
)
def test_trip_details_are_consistent(case: dict) -> None:
    trip = case["expected"]["trip"]
    start = date.fromisoformat(trip["start_date"])
    end = date.fromisoformat(trip["end_date"])
    assert (end - start).days + 1 == trip["days"]
    assert trip["budget"]["amount"] > 0
    assert trip["budget"]["currency"] in CURRENCIES
