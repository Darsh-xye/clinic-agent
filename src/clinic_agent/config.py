"""Settings read from environment variables or a .env file."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://clinic:clinic@localhost:5432/clinic"
    clinic_id: int = 1

    # LLM. The key is only needed to talk to the agent for real; tests use a stub.
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_reasoning_effort: str | None = "low"  # gpt-oss only: low, medium or high
    llm_timeout_s: float = 5.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
