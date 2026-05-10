"""Provider detection from model_id and a per-provider semaphore registry.

The registry is module-level so multiple ``LiteLLMAdapter`` instances for
the same provider share one rate-limit budget. ``override`` replaces the
registry entry; "last override wins" is intentional — there is one limit
per provider, period.
"""

from __future__ import annotations

import asyncio

_DEFAULT_LIMITS: dict[str, int] = {
    "openai": 8,
    "anthropic": 4,
    # Groq's free tier ceiling is 12k tokens-per-minute; Spider prompts are
    # ~800-1000 tokens each so anything above 1 concurrent call quickly
    # busts the bucket. Bump this if you have a paid Dev-tier key.
    "groq": 1,
    "ollama": 2,
    "unknown": 4,
}

_semaphores: dict[str, asyncio.Semaphore] = {}


def provider_for(model_id: str) -> str:
    """Map a model_id to a coarse provider name used for semaphore keying."""
    if "/" in model_id:
        return model_id.split("/", 1)[0]
    if model_id.startswith(("gpt-", "o1-", "o3-", "o4-")):
        return "openai"
    if model_id.startswith("claude-"):
        return "anthropic"
    return "unknown"


def semaphore_for(provider: str, override: int | None = None) -> asyncio.Semaphore:
    """Return the registry entry for ``provider``, creating it on first use.

    If ``override`` is given, replace the registry entry with a fresh
    ``asyncio.Semaphore(override)``. Subsequent default-only calls return
    the overridden semaphore.
    """
    if override is not None:
        existing = _semaphores.get(provider)
        # Only replace when the override actually changes the limit; this
        # preserves singleton identity when the same value is set twice.
        if existing is None or existing._value != override:
            _semaphores[provider] = asyncio.Semaphore(override)
        return _semaphores[provider]
    if provider not in _semaphores:
        limit = _DEFAULT_LIMITS.get(provider, _DEFAULT_LIMITS["unknown"])
        _semaphores[provider] = asyncio.Semaphore(limit)
    return _semaphores[provider]


def _reset_for_tests() -> None:
    """Test helper: clear the semaphore registry."""
    _semaphores.clear()
