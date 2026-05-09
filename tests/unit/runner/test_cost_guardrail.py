"""Tests for the cost guardrail."""

from __future__ import annotations

import pytest

from evalforge.runner.cost_guardrail import (
    CostBudgetExceeded,
    compose_callbacks,
    make_guardrail,
)


@pytest.mark.fast
def test_guardrail_below_limit_does_not_raise() -> None:
    g = make_guardrail(max_cost_usd=1.0)
    g(1, 10, 0.5)
    g(2, 10, 0.99)


@pytest.mark.fast
def test_guardrail_at_exact_limit_does_not_raise() -> None:
    # Equality means we've hit but not exceeded; treat as ok.
    g = make_guardrail(max_cost_usd=1.0)
    g(1, 10, 1.0)


@pytest.mark.fast
def test_guardrail_over_limit_raises_with_fields() -> None:
    g = make_guardrail(max_cost_usd=1.0)
    with pytest.raises(CostBudgetExceeded) as exc:
        g(5, 10, 1.50)
    err = exc.value
    assert err.spent == 1.50
    assert err.limit == 1.0
    assert err.completed == 5


@pytest.mark.fast
def test_guardrail_zero_limit_is_disabled() -> None:
    # 0 means "no limit" — sentinel for the CLI to pass through unconditionally.
    g = make_guardrail(max_cost_usd=0.0)
    g(99, 100, 999.0)  # never raises


@pytest.mark.fast
def test_guardrail_negative_limit_is_disabled() -> None:
    g = make_guardrail(max_cost_usd=-1.0)
    g(99, 100, 999.0)


@pytest.mark.fast
def test_compose_callbacks_fires_each_in_order() -> None:
    calls: list[str] = []

    def cb_a(c: int, t: int, cost: float) -> None:
        calls.append(f"a:{c}")

    def cb_b(c: int, t: int, cost: float) -> None:
        calls.append(f"b:{c}")

    composed = compose_callbacks(cb_a, cb_b)
    composed(1, 10, 0.0)
    composed(2, 10, 0.0)
    assert calls == ["a:1", "b:1", "a:2", "b:2"]


@pytest.mark.fast
def test_compose_callbacks_skips_none() -> None:
    calls: list[int] = []

    def cb(c: int, t: int, cost: float) -> None:
        calls.append(c)

    composed = compose_callbacks(None, cb, None)
    composed(1, 10, 0.0)
    assert calls == [1]


@pytest.mark.fast
def test_compose_callbacks_short_circuits_on_raise() -> None:
    """If the guardrail raises, downstream callbacks should not fire.

    Important so the progress bar doesn't update with the over-limit
    cost (which would briefly show a misleading number before the
    abort propagates).
    """
    calls: list[int] = []
    g = make_guardrail(max_cost_usd=1.0)

    def cb_after(c: int, t: int, cost: float) -> None:
        calls.append(c)

    composed = compose_callbacks(g, cb_after)
    composed(1, 10, 0.5)  # ok
    assert calls == [1]
    with pytest.raises(CostBudgetExceeded):
        composed(2, 10, 1.5)
    assert calls == [1]  # cb_after did not fire after the raise


@pytest.mark.fast
def test_cost_budget_exceeded_message_is_useful() -> None:
    err = CostBudgetExceeded(spent=2.50, limit=1.00, completed=42)
    msg = str(err)
    assert "$2.5" in msg
    assert "$1.0" in msg
    assert "42" in msg
