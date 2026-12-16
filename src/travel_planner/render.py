"""Readable text output for a trip plan, as shown by `travel-planner plan`."""

from travel_planner.schemas import Money, TripPlan

STATUS_TITLES = {
    "plan": "Trip plan",
    "needs_clarification": "More details needed",
    "over_budget": "Over budget",
    "declined": "Not a trip request",
}


def money(value: Money | None) -> str:
    return f"{value.amount:,.0f} {value.currency}" if value else "price unknown"


def render_plan(plan: TripPlan) -> str:
    lines = [STATUS_TITLES[plan.status], "=" * len(STATUS_TITLES[plan.status]), plan.summary]
    request = plan.request
    if request:
        dates = f"{request.start_date} to {request.end_date}" if request.start_date else ""
        details = [request.city, f"from {request.origin}" if request.origin else "", dates]
        if request.budget:
            details.append(f"budget {money(request.budget)}")
        lines += ["", " | ".join(part for part in details if part)]
    if plan.questions:
        lines += ["", "Questions:", *(f"- {question}" for question in plan.questions)]
    for day in plan.days:
        lines += ["", f"Day {day.day}" + (f" ({day.date})" if day.date else "")]
        for activity in day.activities:
            cost = f" [{money(activity.estimated_cost)}]" if activity.estimated_cost else ""
            lines.append(f"  {activity.time_of_day:<9} {activity.title}{cost}")
            lines.append(f"            {activity.description}")
    if plan.flights:
        lines += ["", "Flights:"]
        for flight in plan.flights:
            departs = f", departs {flight.departure_time}" if flight.departure_time else ""
            lines.append(f"- {flight.description}{departs}: {money(flight.estimated_price)}")
    if plan.hotels:
        lines += ["", "Hotels:"]
        for hotel in plan.hotels:
            lines.append(f"- {hotel.name}, {hotel.area}: {money(hotel.price_per_night)} a night")
    if plan.costs:
        lines += ["", "Estimated costs:"]
        lines += [f"- {line.category}: {money(line.estimate)}" for line in plan.costs]
        lines.append(f"  Total: {money(plan.total_cost)}")
    if plan.practical_info:
        lines += ["", "Practical information:", *(f"- {info}" for info in plan.practical_info)]
    if plan.sources:
        lines += ["", "Sources:", *(f"- {url}" for url in plan.sources)]
    return "\n".join(lines)
