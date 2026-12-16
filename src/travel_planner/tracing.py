"""LangSmith tracing setup.

LangChain and LangGraph send traces when LANGSMITH_* variables are set in the process
environment. Settings read `.env` without exporting it, so the values are exported here,
once, before the agent runs.
"""

import os

from travel_planner.config import Settings


def configure_tracing(settings: Settings) -> str | None:
    """Turn tracing on or off for this process. Returns a warning to show, if any."""
    if not settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "false"
        return None
    if settings.langsmith_api_key is None:
        os.environ["LANGSMITH_TRACING"] = "false"
        return "LANGSMITH_TRACING is true but LANGSMITH_API_KEY is empty: tracing is off."
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return None
