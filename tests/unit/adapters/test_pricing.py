"""Tests for the private pricing helper."""

from __future__ import annotations

import pytest

from evalforge.adapters._pricing import (
    _reset_warned_for_tests,
    compute_cost,
    load_pricing,
)


@pytest.fixture(autouse=True)
def _reset() -> None:
    _reset_warned_for_tests()


@pytest.mark.fast
def test_load_pricing_returns_dict_with_known_model() -> None:
    pricing = load_pricing()
    assert "gpt-4o-mini" in pricing
    assert pricing["gpt-4o-mini"]["input"] == pytest.approx(0.150)
    assert pricing["gpt-4o-mini"]["output"] == pytest.approx(0.600)


@pytest.mark.fast
def test_compute_cost_known_model() -> None:
    cost = compute_cost("gpt-4o-mini", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.150 + 0.600)


@pytest.mark.fast
def test_compute_cost_zero_priced_local_model() -> None:
    cost = compute_cost("ollama/qwen2.5-coder:32b", 5000, 5000)
    assert cost == 0.0


@pytest.mark.fast
def test_compute_cost_unknown_model_returns_none_with_one_warning() -> None:
    with pytest.warns(UserWarning, match="no pricing entry"):
        first = compute_cost("model-that-does-not-exist", 100, 100)
    assert first is None

    # Second call with the same model_id must not warn again.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning becomes an exception
        second = compute_cost("model-that-does-not-exist", 100, 100)
    assert second is None


@pytest.mark.fast
def test_compute_cost_partial_token_counts() -> None:
    # 250k input @ $0.150/M = $0.0375; 750k output @ $0.600/M = $0.450
    cost = compute_cost("gpt-4o-mini", 250_000, 750_000)
    assert cost == pytest.approx(0.0375 + 0.450)
