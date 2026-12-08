"""Provider construction and injection."""

from __future__ import annotations

from functools import lru_cache

from app.ai.providers.base import EmbeddingProvider, LLMProvider
from app.core.config import get_settings
from app.core.errors import AIUnavailableError


@lru_cache
def get_llm_provider() -> LLMProvider:
    settings = get_settings().ai
    if not settings.is_configured:
        raise AIUnavailableError()
    from app.ai.providers.gemini import GeminiProvider

    return GeminiProvider(settings)


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    settings = get_settings().ai
    if not settings.is_configured:
        raise AIUnavailableError()
    from app.ai.providers.gemini import GeminiEmbeddingProvider

    return GeminiEmbeddingProvider(settings)


def ai_is_available() -> bool:
    settings = get_settings().ai
    if settings.assistant_backend == "local":
        return True
    return settings.is_configured
