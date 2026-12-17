"""Weather for a city and dates, from Open-Meteo (free, no API key).

Forecasts only reach 16 days ahead, and most trips are further away than that. For those,
the weather on the same dates one year earlier is returned instead, clearly labelled, as a
guide to what to expect.
"""

from datetime import date

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_DAYS = 16
MAX_DAYS = 14
TIMEOUT_SECONDS = 20

WEATHER_DESCRIPTION = (
    "Get the weather for a city between two dates (YYYY-MM-DD): daily highs, lows and "
    "rain. Trips within 16 days get a forecast; later trips get last year's weather on "
    "the same dates, as a guide."
)


def find_city(name: str) -> dict | None:
    """Look up a city's coordinates. Returns None if no place matches."""
    response = httpx.get(
        GEOCODING_URL,
        params={"name": name, "count": 1, "language": "en"},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        return None
    return results[0]


def one_year_earlier(day: date) -> date:
    """The same calendar day one year earlier; 29 February becomes 28 February."""
    try:
        return day.replace(year=day.year - 1)
    except ValueError:
        return day.replace(year=day.year - 1, day=28)


def daily_weather(url: str, place: dict, start: date, end: date) -> list[str]:
    """Fetch daily highs, lows and rain, one formatted line per day."""
    response = httpx.get(
        url,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    daily = response.json()["daily"]
    lines = []
    for day, high, low, rain in zip(
        daily["time"],
        daily["temperature_2m_max"],
        daily["temperature_2m_min"],
        daily["precipitation_sum"],
        strict=True,
    ):
        lines.append(f"{day}: {low:.0f} to {high:.0f} °C, {rain:.1f} mm rain")
    return lines


def get_weather(city: str, start_date: str, end_date: str, today: date | None = None) -> str:
    """Describe the weather for a trip, as text for the model to read."""
    today = today or date.today()

    # Check the dates before making any request.
    try:
        start = date.fromisoformat(start_date)
        end = date.fromisoformat(end_date)
    except ValueError:
        return "Dates must be in YYYY-MM-DD format."
    if end < start:
        return "The end date is before the start date."
    if start < today:
        return "Those dates are in the past, so there is no weather to look up."
    if (end - start).days + 1 > MAX_DAYS:
        return f"Ask for at most {MAX_DAYS} days at a time."

    try:
        place = find_city(city)
        if place is None:
            return f"No place called {city!r} was found. Try adding the country."
        name = f"{place['name']}, {place.get('country', '')}".strip(", ")

        # Within forecast range: the real forecast.
        if (end - today).days < FORECAST_DAYS:
            lines = daily_weather(FORECAST_URL, place, start, end)
            heading = f"Forecast for {name}:"
        # Further ahead: last year's weather on the same dates, as a guide.
        else:
            last_year_start = one_year_earlier(start)
            last_year_end = last_year_start + (end - start)
            lines = daily_weather(ARCHIVE_URL, place, last_year_start, last_year_end)
            heading = (
                f"{name}: forecasts only reach {FORECAST_DAYS} days ahead, so this is the "
                f"actual weather on the same dates in {last_year_start.year}, as a guide:"
            )
    except Exception as error:
        return f"Weather lookup failed ({type(error).__name__}). Continue without it."

    return "\n".join([heading, *lines])
