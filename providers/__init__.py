from __future__ import annotations

from .base import ImagePart, Part, Provider, ProviderError, Result, Usage


def make_provider(name: str, model: str, effort: str) -> Provider:
    # Imported lazily so one provider's SDK issue doesn't break the others.
    if name == "claude":
        from .claude import ClaudeProvider

        return ClaudeProvider(model, effort)
    if name == "openai":
        from .openai_ import OpenAIProvider

        return OpenAIProvider(model, effort)
    if name == "gemini":
        from .gemini import GeminiProvider

        return GeminiProvider(model, effort)
    raise ValueError(f"Unknown provider {name!r} (claude | openai | gemini)")


__all__ = ["make_provider", "ImagePart", "Part", "Provider", "ProviderError", "Result", "Usage"]
