"""Tests for loading and validating application settings."""

import pytest
from pydantic import ValidationError

from travel_planner.config import Settings

REQUIRED = {
    "OPENROUTER_API_KEY": "test-openrouter-key",
    "LLM_MODEL": "provider/model-name",
    "TAVILY_API_KEY": "test-tavily-key",
}
OPTIONAL = (
    "LANGSMITH_API_KEY",
    "LANGSMITH_TRACING",
    "ENVIRONMENT",
    "LLM_PROVIDER",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_RETRIES",
    "TAVILY_MAX_RESULTS",
    "JUDGE_MODEL",
    "LLM_MAX_TOKENS",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSIONS",
)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Start every test from a clean environment with only the required variables set."""
    for name in (*REQUIRED, *OPTIONAL):
        monkeypatch.delenv(name, raising=False)
    for name, value in REQUIRED.items():
        monkeypatch.setenv(name, value)
    return monkeypatch


def test_loads_required_values_from_environment(env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    assert settings.openrouter_api_key.get_secret_value() == "test-openrouter-key"
    assert settings.llm_model == "provider/model-name"
    assert settings.environment == "development"


def test_missing_required_value_fails_at_startup(env: pytest.MonkeyPatch) -> None:
    env.delenv("TAVILY_API_KEY")
    with pytest.raises(ValidationError, match="tavily_api_key"):
        Settings(_env_file=None)


def test_invalid_choice_is_rejected(env: pytest.MonkeyPatch) -> None:
    env.setenv("ENVIRONMENT", "staging")
    with pytest.raises(ValidationError, match="environment"):
        Settings(_env_file=None)


def test_secrets_are_hidden_when_printed(env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    assert "test-openrouter-key" not in repr(settings)
    assert "test-tavily-key" not in str(settings)


def test_optional_tracing_is_off_by_default(env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    assert settings.langsmith_api_key is None
    assert settings.langsmith_tracing is False


def test_llm_defaults(env: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_provider is None
    assert settings.llm_timeout_seconds == 60
    assert settings.llm_max_retries == 2


def test_negative_retries_are_rejected(env: pytest.MonkeyPatch) -> None:
    env.setenv("LLM_MAX_RETRIES", "-1")
    with pytest.raises(ValidationError, match="llm_max_retries"):
        Settings(_env_file=None)
