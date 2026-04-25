"""Application configuration via pydantic-settings; all values sourced from environment or .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralised settings for RegQ — every configurable value lives here."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # App
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    mcp_port: int = 8001

    # LLM
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "regqpassword"

    # Storage
    database_url: str = "sqlite+aiosqlite:///./data/regq.db"
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "cfr_sections"

    # eCFR
    ecfr_base_url: str = "https://www.ecfr.gov/api/versioner/v1"
    ecfr_search_url: str = "https://www.ecfr.gov/api/search/v1"
    ecfr_timeout: int = 30
    ecfr_cache_ttl_hours: int = 24

    # LangSmith (optional)
    langsmith_api_key: str = ""
    langsmith_project: str = "regq"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached Settings singleton."""
    return Settings()
