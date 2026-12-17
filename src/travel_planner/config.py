"""Application settings, loaded from environment variables and an optional `.env` file.

Required values have no default: the application fails at startup with a clear error if
any are missing, rather than failing later in the middle of a request.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration for the application. Field names map to upper-case env vars."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Runtime
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # LLM provider (OpenRouter exposes an OpenAI-compatible API)
    openrouter_api_key: SecretStr
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str
    # Pin one OpenRouter provider (its slug, e.g. the model maker's); empty = OpenRouter routes
    llm_provider: str | None = None
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    # Most tokens one model reply may contain, so a runaway reply is cut off
    llm_max_tokens: int = Field(default=16000, ge=256)
    # Model that grades answers in evaluations; empty = the same model as LLM_MODEL
    judge_model: str | None = None

    # Web search
    tavily_api_key: SecretStr
    tavily_max_results: int = Field(default=5, ge=1, le=20)
    # Embedding model for the city guides (through OpenRouter) and its vector size
    embedding_model: str = "openai/text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=1)

    # Tracing and evaluation (optional during development)
    langsmith_api_key: SecretStr | None = None
    langsmith_tracing: bool = False
    langsmith_project: str = "travel-planner-agent"

    # Database (matches the local docker-compose service)
    database_url: SecretStr = SecretStr("postgresql://travel:travel@localhost:5432/travel_planner")


@lru_cache
def get_settings() -> Settings:
    """Return the settings, loaded once and reused."""
    return Settings()
