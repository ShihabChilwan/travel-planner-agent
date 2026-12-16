"""Chat model construction.

All LLM calls go through OpenRouter's OpenAI-compatible API. This module is the single place
where the chat model is created, so the model, provider routing, timeouts and retries are
configured once and applied everywhere.
"""

from typing import Any

from langchain_openai import ChatOpenAI

from travel_planner.config import Settings, get_settings


def provider_preferences(settings: Settings) -> dict[str, Any]:
    """Build OpenRouter's `provider` routing object for each request.

    - `require_parameters`: route only to providers that support every parameter sent,
      so requests that include tools never reach a provider without tool calling.
    - When `LLM_PROVIDER` is set, requests are pinned to that provider with no fallbacks,
      keeping behaviour consistent between runs and evaluations.
    """
    preferences: dict[str, Any] = {"require_parameters": True}
    if settings.llm_provider:
        preferences["order"] = [settings.llm_provider]
        preferences["allow_fallbacks"] = False
    return preferences


def get_chat_model(settings: Settings | None = None, model: str | None = None) -> ChatOpenAI:
    """Return the configured chat model, or another OpenRouter model with the same settings."""
    settings = settings or get_settings()
    return ChatOpenAI(
        model=model or settings.llm_model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        extra_body={
            "provider": provider_preferences(settings),
            "max_tokens": settings.llm_max_tokens,
        },
    )
