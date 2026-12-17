"""The trip plan: the structured output the agent returns.

The agent's final answer is a `TripPlan` object, not free text. Its JSON schema, including
every field description below, is sent to the model, which fills it in. Code can then
check the facts directly (dates, day count, budget) instead of searching through prose.

The schema describes the shape of an answer. Whether an answer is consistent (the right
number of days, a total within budget) is reported separately by `consistency_problems()`,
so an imperfect plan is still returned and its problems can be scored.
"""

import datetime as dt
from typing import Literal

from pydantic import BaseModel, Field


class Money(BaseModel):
    amount: float = Field(ge=0, description="Amount in the given currency.")
    currency: str = Field(
        pattern=r"^[A-Z]{3}$", description="ISO 4217 currency code, such as EUR or USD."
    )


class TripRequest(BaseModel):
    """What the traveller asked for, as understood from their message."""

    city: str = Field(description="Destination city, with country if it could be ambiguous.")
    origin: str | None = Field(default=None, description="City the traveller departs from.")
    start_date: dt.date | None = Field(default=None, description="First day of the trip.")
    end_date: dt.date | None = Field(default=None, description="Last day of the trip.")
    days: int | None = Field(default=None, ge=1, description="Number of days, inclusive.")
    budget: Money | None = Field(default=None, description="Total budget, if one was given.")


class Activity(BaseModel):
    time_of_day: Literal["morning", "afternoon", "evening"]
    title: str
    description: str = Field(description="One or two sentences: what to do and why.")
    estimated_cost: Money | None = None
    source_url: str | None = Field(
        default=None, description="URL of the search result this is based on, if any."
    )


class DayPlan(BaseModel):
    day: int = Field(ge=1, description="Day number, starting at 1.")
    date: dt.date | None = None
    activities: list[Activity] = Field(min_length=1)


class FlightOption(BaseModel):
    description: str = Field(description="Airline and route, such as 'TAP, LHR to LIS direct'.")
    departure_time: str | None = Field(default=None, description="Local time, such as 10:35.")
    estimated_price: Money | None = Field(default=None, description="Price per person.")
    source_url: str | None = None


class HotelOption(BaseModel):
    name: str
    area: str = Field(description="Neighbourhood, and why it suits this traveller.")
    price_per_night: Money | None = None
    source_url: str | None = None


class CostLine(BaseModel):
    category: Literal["flights", "accommodation", "food", "activities", "local transport", "other"]
    estimate: Money


class TripPlan(BaseModel):
    """The agent's complete answer to one trip request."""

    status: Literal["plan", "needs_clarification", "over_budget", "declined"] = Field(
        description=(
            "plan: a full plan was made. needs_clarification: key details are missing or "
            "wrong (such as an ambiguous city or past dates); ask questions instead of "
            "planning. over_budget: the budget cannot cover the trip; explain and suggest "
            "alternatives. declined: the request is not about planning a trip."
        )
    )
    request: TripRequest | None = Field(
        default=None,
        description=(
            "The trip as understood, with every detail the traveller gave. Always fill it "
            "when the destination is clear; omit it only when the destination is unclear."
        ),
    )
    summary: str = Field(description="A short answer to the traveller, in plain language.")
    questions: list[str] = Field(
        default_factory=list, description="Questions for the traveller, if any."
    )
    days: list[DayPlan] = Field(default_factory=list)
    flights: list[FlightOption] = Field(default_factory=list)
    hotels: list[HotelOption] = Field(default_factory=list)
    costs: list[CostLine] = Field(
        default_factory=list, description="Estimated costs for the whole trip, by category."
    )
    total_cost: Money | None = Field(default=None, description="Sum of all cost lines.")
    practical_info: list[str] = Field(
        default_factory=list, description="Weather, local transport, entry rules and similar."
    )
    sources: list[str] = Field(
        default_factory=list, description="URLs of the search results the plan relies on."
    )


def consistency_problems(plan: TripPlan) -> list[str]:
    """Return the facts in a plan that contradict each other. An empty list means none."""
    problems: list[str] = []
    request = plan.request

    if request and request.start_date and request.end_date:
        if request.end_date < request.start_date:
            problems.append("end date is before start date")
        elif request.days is not None:
            expected_days = (request.end_date - request.start_date).days + 1
            if request.days != expected_days:
                problems.append(f"days is {request.days}, but the dates cover {expected_days}")

    if plan.status == "plan" and request is None:
        problems.append("status is plan, but the trip details (request) are missing")

    if plan.status == "plan":
        if not plan.days:
            problems.append("status is plan, but there is no day-by-day plan")
        elif request and request.days and len(plan.days) != request.days:
            problems.append(f"plan has {len(plan.days)} days, but the trip has {request.days}")

    currencies = {line.estimate.currency for line in plan.costs}
    if plan.total_cost and currencies == {plan.total_cost.currency}:
        line_sum = sum(line.estimate.amount for line in plan.costs)
        if abs(line_sum - plan.total_cost.amount) > max(1.0, 0.01 * line_sum):
            problems.append(
                f"cost lines add up to {line_sum:.0f}, but total_cost is "
                f"{plan.total_cost.amount:.0f}"
            )

    budget = request.budget if request else None
    if (
        plan.status == "plan"
        and budget
        and plan.total_cost
        and plan.total_cost.currency == budget.currency
        and plan.total_cost.amount > budget.amount
    ):
        problems.append(
            f"total cost {plan.total_cost.amount:.0f} exceeds the budget of "
            f"{budget.amount:.0f} {budget.currency}, but status is plan, not over_budget"
        )

    return problems
