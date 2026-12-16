"""Tests for chat model construction. No requests are sent to OpenRouter."""

import pytest

from travel_planner.config import Settings
from travel_planner.llm import get_chat_model, provider_preferences


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    for name in (
        "LLM_PROVIDER",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_RETRIES",
        "LLM_MAX_TOKENS",
        "OPENROUTER_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("LLM_MODEL", "provider/model-name")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    return Settings(_env_file=None)


def test_model_uses_configured_values(settings: Settings) -> None:
    model = get_chat_model(settings)
    assert model.model_name == "provider/model-name"
    assert model.openai_api_base == "https://openrouter.ai/api/v1"
    assert model.openai_api_key.get_secret_value() == "test-openrouter-key"
    assert model.request_timeout == 60
    assert model.max_retries == 2


def test_without_provider_openrouter_routes_freely(settings: Settings) -> None:
    assert provider_preferences(settings) == {"require_parameters": True}


def test_provider_is_pinned_without_fallbacks(settings: Settings) -> None:
    pinned = settings.model_copy(update={"llm_provider": "example-provider"})
    assert provider_preferences(pinned) == {
        "require_parameters": True,
        "order": ["example-provider"],
        "allow_fallbacks": False,
    }
    assert get_chat_model(pinned).extra_body["provider"] == provider_preferences(pinned)


def test_reply_length_is_capped(settings: Settings) -> None:
    assert get_chat_model(settings).extra_body["max_tokens"] == 16000
