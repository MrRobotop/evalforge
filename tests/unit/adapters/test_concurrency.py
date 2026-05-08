"""Tests for provider detection and the semaphore registry."""

from __future__ import annotations

import asyncio

import pytest

from evalforge.adapters._concurrency import (
    _DEFAULT_LIMITS,
    _reset_for_tests,
    provider_for,
    semaphore_for,
)


@pytest.fixture(autouse=True)
def _reset() -> None:
    _reset_for_tests()


@pytest.mark.fast
@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("gpt-4o-mini", "openai"),
        ("gpt-4o", "openai"),
        ("o1-preview", "openai"),
        ("o3-mini", "openai"),
        ("claude-sonnet-4-6", "anthropic"),
        ("claude-haiku-4-5-20251001", "anthropic"),
        ("groq/llama-3.3-70b-versatile", "groq"),
        ("ollama/qwen2.5-coder:32b", "ollama"),
        ("totally-novel-model", "unknown"),
    ],
)
def test_provider_for(model_id: str, expected: str) -> None:
    assert provider_for(model_id) == expected


@pytest.mark.fast
def test_semaphore_for_returns_singleton_per_provider() -> None:
    a = semaphore_for("openai")
    b = semaphore_for("openai")
    assert a is b


@pytest.mark.fast
def test_semaphore_for_uses_default_limit() -> None:
    sem = semaphore_for("openai")
    # Internal: asyncio.Semaphore exposes _value publicly via repr.
    assert sem._value == _DEFAULT_LIMITS["openai"]  # type: ignore[attr-defined]


@pytest.mark.fast
def test_semaphore_for_override_replaces_registry_entry() -> None:
    first = semaphore_for("openai")
    second = semaphore_for("openai", override=2)
    assert second is not first
    assert second._value == 2  # type: ignore[attr-defined]
    third = semaphore_for("openai")
    assert third is second  # subsequent default-call returns the override-2 sem


@pytest.mark.fast
def test_concurrency_cap_actually_caps_in_flight() -> None:
    semaphore_for("openai", override=2)
    peak = 0
    in_flight = 0

    async def task() -> None:
        nonlocal peak, in_flight
        async with semaphore_for("openai"):
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1

    async def run_all() -> None:
        await asyncio.gather(*[task() for _ in range(5)])

    asyncio.run(run_all())
    assert peak == 2, f"expected peak in-flight 2, got {peak}"
