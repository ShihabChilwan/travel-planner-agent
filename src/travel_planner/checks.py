"""Live checks that the configured API keys and model work.

Each check sends one small real request and reports the result. They run on demand with
`travel-planner check`, never in the unit tests, because they need real keys and a network.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import psycopg
from langsmith import Client

from travel_planner.config import Settings
from travel_planner.llm import get_chat_model

TAVILY_USAGE_URL = "https://api.tavily.com/usage"
TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one check. `ok` is None when the check was skipped."""

    name: str
    ok: bool | None
    detail: str


def check_openrouter(settings: Settings) -> CheckResult:
    """Send one short prompt through the configured model and provider routing."""
    started = time.perf_counter()
    reply = get_chat_model(settings).invoke("Reply with the single word OK.")
    seconds = time.perf_counter() - started
    provider = settings.llm_provider or "chosen by OpenRouter"
    answer = str(reply.content).strip()[:40]
    return CheckResult(
        "OpenRouter",
        True,
        f"{settings.llm_model} (provider: {provider}) replied {answer!r} in {seconds:.1f} s",
    )


def check_tavily(settings: Settings) -> CheckResult:
    """Read the key's usage from Tavily. Validates the key without running a search."""
    response = httpx.get(
        TAVILY_USAGE_URL,
        headers={"Authorization": f"Bearer {settings.tavily_api_key.get_secret_value()}"},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    key = response.json().get("key", {})
    limit = key.get("limit")
    used = f"{key.get('usage', 0)} of {limit}" if limit is not None else f"{key.get('usage', 0)}"
    return CheckResult("Tavily", True, f"key valid, {used} credits used")


def check_langsmith(settings: Settings) -> CheckResult:
    """List one project to confirm the key. Skipped when no key is configured."""
    if settings.langsmith_api_key is None:
        return CheckResult("LangSmith", None, "LANGSMITH_API_KEY not set (optional)")
    client = Client(api_key=settings.langsmith_api_key.get_secret_value())
    list(client.list_projects(limit=1))
    tracing = "on" if settings.langsmith_tracing else "off"
    return CheckResult(
        "LangSmith", True, f"key valid, project {settings.langsmith_project!r}, tracing {tracing}"
    )


def check_database(settings: Settings) -> CheckResult:
    """Connect, and confirm the pgvector extension is installed."""
    with psycopg.connect(settings.database_url.get_secret_value(), connect_timeout=5) as db:
        server = db.execute("SHOW server_version").fetchone()[0]
        vector = db.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    if vector is None:
        return CheckResult("Database", False, f"PostgreSQL {server}, but pgvector is missing")
    return CheckResult("Database", True, f"PostgreSQL {server} with pgvector {vector[0]}")


CHECKS: tuple[tuple[str, Callable[[Settings], CheckResult]], ...] = (
    ("OpenRouter", check_openrouter),
    ("Tavily", check_tavily),
    ("LangSmith", check_langsmith),
    ("Database", check_database),
)


def run_checks(settings: Settings) -> list[CheckResult]:
    """Run every check. A check that raises is reported as failed with the error message."""
    results = []
    for name, check in CHECKS:
        try:
            results.append(check(settings))
        except Exception as error:  # report any failure instead of stopping the other checks
            results.append(CheckResult(name, False, f"{type(error).__name__}: {error}"))
    return results
