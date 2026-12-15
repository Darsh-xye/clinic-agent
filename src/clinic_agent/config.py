"""Settings read from environment variables or a .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://clinic:clinic@localhost:5432/clinic"
    clinic_id: int = 1


@lru_cache
def get_settings() -> Settings:
    return Settings()
