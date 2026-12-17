"""Tests for the weather tool. Requests to Open-Meteo are replaced with fixed answers."""

from datetime import date

import pytest

from travel_planner import weather
from travel_planner.weather import get_weather, one_year_earlier

TODAY = date(2026, 12, 17)
LISBON = {"name": "Lisbon", "country": "Portugal", "latitude": 38.7, "longitude": -9.1}
TWO_DAYS = {
    "daily": {
        "time": ["DAY1", "DAY2"],
        "temperature_2m_max": [24.4, 22.0],
        "temperature_2m_min": [15.6, 14.2],
        "precipitation_sum": [0.0, 3.25],
    }
}


class FakeResponse:
    def __init__(self, body: dict) -> None:
        self.body = body

    def raise_for_status(self) -> None: ...

    def json(self) -> dict:
        return self.body


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Answer geocoding with Lisbon and weather with two days; record what was asked."""
    sent: list[dict] = []

    def fake_get(url: str, params: dict, timeout: float) -> FakeResponse:
        sent.append({"url": url, **params})
        if url == weather.GEOCODING_URL:
            return FakeResponse({"results": [LISBON]})
        return FakeResponse(TWO_DAYS)

    monkeypatch.setattr(weather.httpx, "get", fake_get)
    return sent


def test_trip_within_16_days_gets_the_forecast(requests: list[dict]) -> None:
    text = get_weather("Lisbon", "2026-12-20", "2026-12-21", today=TODAY)
    assert text.startswith("Forecast for Lisbon, Portugal:")
    assert "DAY1: 16 to 24 °C, 0.0 mm rain" in text
    assert requests[1]["url"] == weather.FORECAST_URL
    assert requests[1]["start_date"] == "2026-12-20"


def test_later_trip_gets_last_years_weather_clearly_labelled(requests: list[dict]) -> None:
    text = get_weather("Lisbon", "2027-05-12", "2027-05-13", today=TODAY)
    assert "actual weather on the same dates in 2026, as a guide" in text
    assert requests[1]["url"] == weather.ARCHIVE_URL
    assert (requests[1]["start_date"], requests[1]["end_date"]) == ("2026-05-12", "2026-05-13")


def test_unknown_city(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        weather.httpx, "get", lambda url, params, timeout: FakeResponse({"results": []})
    )
    assert "No place called 'Atlantis'" in get_weather("Atlantis", "2027-05-12", "2027-05-13")


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("12/05/2027", "2027-05-13", "YYYY-MM-DD"),
        ("2027-05-13", "2027-05-12", "end date is before"),
        ("2025-03-10", "2025-03-12", "in the past"),
        ("2027-05-01", "2027-05-31", "at most 14 days"),
    ],
)
def test_bad_dates_are_explained_without_any_request(start: str, end: str, message: str) -> None:
    assert message in get_weather("Lisbon", start, end, today=TODAY)


def test_a_failed_request_is_reported_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(url: str, params: dict, timeout: float) -> FakeResponse:
        raise TimeoutError

    monkeypatch.setattr(weather.httpx, "get", broken)
    text = get_weather("Lisbon", "2027-05-12", "2027-05-13", today=TODAY)
    assert text.startswith("Weather lookup failed (TimeoutError)")


def test_29_february_one_year_earlier() -> None:
    assert one_year_earlier(date(2028, 2, 29)) == date(2027, 2, 28)
