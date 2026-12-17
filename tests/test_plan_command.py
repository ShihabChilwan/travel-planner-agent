"""Tests for `travel-planner plan`, tracing setup and plan rendering. No live requests."""

import json
import os

import pytest

from travel_planner import cli
from travel_planner.agent import AgentResult
from travel_planner.config import Settings
from travel_planner.database import DatabaseUnavailableError
from travel_planner.render import render_plan
from travel_planner.schemas import TripPlan
from travel_planner.tracing import configure_tracing

PLAN = TripPlan.model_validate(
    {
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
            {
                "day": 1,
                "date": "2027-05-12",
                "activities": [
                    {
                        "time_of_day": "evening",
                        "title": "Seafood in Alfama",
                        "description": "Grilled sardines.",
                        "estimated_cost": {"amount": 35, "currency": "EUR"},
                    }
                ],
            }
        ],
        "flights": [
            {
                "description": "TAP, LHR to LIS direct (estimate).",
                "estimated_price": {"amount": 50, "currency": "EUR"},
            }
        ],
        "hotels": [
            {
                "name": "Hotel Lisboa",
                "area": "Baixa (price from listings).",
                "price_per_night": {"amount": 95, "currency": "EUR"},
            }
        ],
        "costs": [{"category": "food", "estimate": {"amount": 35, "currency": "EUR"}}],
        "total_cost": {"amount": 35, "currency": "EUR"},
        "sources": ["https://example.com/alfama"],
    }
)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in ("LANGSMITH_API_KEY", "LANGSMITH_TRACING", "LANGSMITH_PROJECT"):
        monkeypatch.setenv(name, "")  # restored after the test, even if tracing sets it
        monkeypatch.delenv(name)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("LLM_MODEL", "provider/model-name")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    return Settings(_env_file=None)


def test_render_shows_the_plan_readably() -> None:
    text = render_plan(PLAN)
    assert text.startswith("Trip plan\n=========\nTwo relaxed days in Lisbon.")
    assert "Lisbon | from London | 2027-05-12 to 2027-05-13 | budget 800 EUR" in text
    assert "Day 1 (2027-05-12)" in text
    assert "evening   Seafood in Alfama [35 EUR]" in text
    assert "Total: 35 EUR" in text
    assert "- 50 EUR: TAP, LHR to LIS direct (estimate)." in text
    assert "- 95 EUR a night: Hotel Lisboa, Baixa (price from listings)." in text
    assert "- https://example.com/alfama" in text


def test_tracing_is_exported_only_when_enabled_with_a_key(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert configure_tracing(settings) is None
    assert os.environ["LANGSMITH_TRACING"] == "false"

    no_key = settings.model_copy(update={"langsmith_tracing": True})
    assert "LANGSMITH_API_KEY is empty" in configure_tracing(no_key)
    assert os.environ["LANGSMITH_TRACING"] == "false"

    on = Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key="test-ls-key")
    assert configure_tracing(on) is None
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "test-ls-key"
    assert os.environ["LANGSMITH_PROJECT"] == "travel-planner-agent"


def fake_run(plan: TripPlan | None):
    async def run(message: str, metadata: dict, thread_id=None, user_id=None) -> AgentResult:
        assert metadata["model"] == "provider/model-name"
        return AgentResult(plan=plan, messages=[], tool_calls=3)

    return run


def test_plan_command_prints_the_plan(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "plan_trip", fake_run(PLAN))
    assert cli.main(["plan", "2 days in Lisbon"]) == 0
    out = capsys.readouterr()
    assert out.out.startswith("Trip plan")
    assert "3 tool calls" in out.err


def test_plan_command_json_output(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "plan_trip", fake_run(PLAN))
    assert cli.main(["plan", "2 days in Lisbon", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["request"]["city"] == "Lisbon"


def test_plan_command_fails_without_a_plan(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "plan_trip", fake_run(None))
    assert cli.main(["plan", "?"]) == 1


def test_thread_without_a_database_explains_itself(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def no_database(message: str, metadata: dict, thread_id=None, user_id=None):
        raise DatabaseUnavailableError("The database is not reachable.")

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "plan_trip", no_database)
    assert cli.main(["plan", "4 days in Lisbon", "--thread", "lisbon"]) == 2
    assert "--thread and --user need the database" in capsys.readouterr().err
