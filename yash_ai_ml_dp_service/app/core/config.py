"""Application configuration settings."""

from functools import lru_cache
from typing import Any
import os
from app.model.db import init_database, SessionLocal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration values loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)

    app_name: str = "Multiforecasting Tool"
    version: str = "0.1.0"
    debug: bool = False
    openapi_url: str = "/openapi.json"

    # Security
    secret_key: str = "change-me"
    access_token_expire_minutes: int = 30
    algorithm: str = "HS256"

    # Database configuration
    DB_HOST : str = os.getenv("DB_HOST", "localhost") #172.17.0.1
    DB_PORT : str = os.getenv("DB_PORT", "5432")  #5432
    DB_USER : str= os.getenv("DB_USER", "postgres")  # Changed from root to postgres
    DB_PASSWORD : str = os.getenv("DB_PASSWORD", "root")
    DB_NAME : str= os.getenv("DB_NAME", "forecasting_db") 

    DATABASE_URL: str = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

    # CORS
    allowed_hosts: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()  # type: ignore[call-arg]


def settings_as_dict() -> dict[str, Any]:
    """Expose settings as a plain dictionary."""
    return get_settings().model_dump()
