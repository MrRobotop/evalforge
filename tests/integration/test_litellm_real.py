"""Integration smoke test: one real model call.

Skipped when neither OPENAI_API_KEY nor ANTHROPIC_API_KEY is set. Uses a
cheap model and a near-zero output budget to keep cost trivial. Run with:

    uv run pytest -m integration tests/integration/test_litellm_real.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from evalforge.adapters.litellm_adapter import LiteLLMAdapter
from evalforge.runner.cache import ResponseCache

_HAS_ANTHROPIC = bool(os.environ.get("ANTHROPIC_API_KEY"))
_HAS_OPENAI = bool(os.environ.get("OPENAI_API_KEY"))


@pytest.mark.integration
@pytest.mark.skipif(
    not (_HAS_ANTHROPIC or _HAS_OPENAI),
    reason="no model API keys present",
)
def test_real_completion(tmp_path: Path) -> None:
    if _HAS_ANTHROPIC:
        model_id = "claude-haiku-4-5-20251001"
    else:
        model_id = "gpt-4o-mini"

    cache = ResponseCache(tmp_path)  # isolated per test run
    adapter = LiteLLMAdapter(model_id, cache=cache)

    response = asyncio.run(
        adapter.complete(
            "Reply with the single word 'pong' and nothing else.",
            max_tokens=8,
        )
    )

    assert response.text.strip()
    assert response.input_tokens > 0
    assert response.output_tokens > 0
    assert response.cost_usd is not None and response.cost_usd > 0
    assert response.cached is False
    cache.close()
