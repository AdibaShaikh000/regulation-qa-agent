"""LLM factory — single source of truth for the language model instance used across all agents."""

from functools import lru_cache
from typing import Union

from langchain_core.language_models import BaseChatModel

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Return the configured LLM, instantiated once and cached for the process lifetime."""
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY must be set when LLM_PROVIDER=groq")

        logger.info("Using Groq LLM: %s", settings.groq_model)
        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0,
        )

    # Default: Ollama
    from langchain_ollama import ChatOllama

    logger.info("Using Ollama LLM: %s at %s", settings.ollama_model, settings.ollama_base_url)
    return ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        temperature=0,
    )
