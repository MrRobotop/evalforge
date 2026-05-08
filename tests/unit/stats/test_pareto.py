"""Tests for pareto_frontier and is_dominated."""

from __future__ import annotations

import pytest

from evalforge.stats.pareto import is_dominated, pareto_frontier

_DIMS = ("cost", "accuracy")
_LIB = (True, False)  # cost: lower better; accuracy: higher better


def _p(name: str, cost: float, accuracy: float) -> dict[str, object]:
    return {"name": name, "cost": cost, "accuracy": accuracy}


@pytest.mark.fast
def test_pareto_frontier_simple_two_points() -> None:
    # B dominates A (cheaper AND more accurate). Frontier = {B}.
    a = _p("A", cost=1.0, accuracy=0.5)
    b = _p("B", cost=0.5, accuracy=0.7)
    front = pareto_frontier([a, b], dimensions=_DIMS, lower_is_better=_LIB)
    assert len(front) == 1
    assert front[0]["name"] == "B"


@pytest.mark.fast
def test_pareto_frontier_three_point_classic() -> None:
    # A: cheap but inaccurate; B: middle on both; C: expensive but accurate.
    # All three are non-dominated.
    a = _p("A", cost=0.1, accuracy=0.4)
    b = _p("B", cost=0.5, accuracy=0.7)
    c = _p("C", cost=1.0, accuracy=0.9)
    front = pareto_frontier([a, b, c], dimensions=_DIMS, lower_is_better=_LIB)
    assert {p["name"] for p in front} == {"A", "B", "C"}


@pytest.mark.fast
def test_pareto_frontier_dominated_point_excluded() -> None:
    # D is strictly dominated by B (more expensive AND less accurate).
    a = _p("A", cost=0.1, accuracy=0.4)
    b = _p("B", cost=0.5, accuracy=0.7)
    c = _p("C", cost=1.0, accuracy=0.9)
    d = _p("D", cost=0.6, accuracy=0.6)
    front = pareto_frontier([a, b, c, d], dimensions=_DIMS, lower_is_better=_LIB)
    assert {p["name"] for p in front} == {"A", "B", "C"}


@pytest.mark.fast
def test_pareto_frontier_preserves_input_order() -> None:
    a = _p("A", cost=0.1, accuracy=0.4)
    b = _p("B", cost=0.5, accuracy=0.7)
    c = _p("C", cost=1.0, accuracy=0.9)
    front_abc = pareto_frontier([a, b, c], dimensions=_DIMS, lower_is_better=_LIB)
    front_cba = pareto_frontier([c, b, a], dimensions=_DIMS, lower_is_better=_LIB)
    assert [p["name"] for p in front_abc] == ["A", "B", "C"]
    assert [p["name"] for p in front_cba] == ["C", "B", "A"]


@pytest.mark.fast
def test_pareto_frontier_duplicates_retained() -> None:
    # Two points with identical values are not strictly dominated by
    # each other (no strict-better dimension); both kept.
    a1 = _p("A1", cost=0.5, accuracy=0.7)
    a2 = _p("A2", cost=0.5, accuracy=0.7)
    front = pareto_frontier([a1, a2], dimensions=_DIMS, lower_is_better=_LIB)
    assert len(front) == 2
    assert {p["name"] for p in front} == {"A1", "A2"}


@pytest.mark.fast
def test_pareto_frontier_all_dominated_except_one() -> None:
    # B has the lowest cost AND the highest accuracy. Everyone else is
    # strictly dominated.
    points = [
        _p("A", cost=0.5, accuracy=0.5),
        _p("B", cost=0.1, accuracy=0.9),
        _p("C", cost=0.7, accuracy=0.6),
    ]
    front = pareto_frontier(points, dimensions=_DIMS, lower_is_better=_LIB)
    assert len(front) == 1
    assert front[0]["name"] == "B"


@pytest.mark.fast
def test_pareto_frontier_three_dimensions() -> None:
    # cost (lower better), latency (lower better), accuracy (higher better).
    dims = ("cost", "latency", "accuracy")
    lib = (True, True, False)
    points = [
        {"name": "A", "cost": 0.1, "latency": 100, "accuracy": 0.5},
        {"name": "B", "cost": 0.5, "latency": 50, "accuracy": 0.7},
        # C is strictly worse than B on every dimension → dominated.
        {"name": "C", "cost": 0.6, "latency": 60, "accuracy": 0.6},
    ]
    front = pareto_frontier(points, dimensions=dims, lower_is_better=lib)
    assert {p["name"] for p in front} == {"A", "B"}


@pytest.mark.fast
def test_is_dominated_returns_true_for_dominated_point() -> None:
    a = _p("A", cost=0.5, accuracy=0.5)
    b = _p("B", cost=0.4, accuracy=0.6)
    assert is_dominated(a, [a, b], dimensions=_DIMS, lower_is_better=_LIB)
    assert not is_dominated(b, [a, b], dimensions=_DIMS, lower_is_better=_LIB)


@pytest.mark.fast
def test_is_dominated_self_excluded() -> None:
    # A point doesn't dominate itself.
    a = _p("A", cost=0.5, accuracy=0.5)
    assert not is_dominated(a, [a], dimensions=_DIMS, lower_is_better=_LIB)


@pytest.mark.fast
def test_pareto_frontier_empty_input() -> None:
    front = pareto_frontier([], dimensions=_DIMS, lower_is_better=_LIB)
    assert front == []


@pytest.mark.fast
def test_pareto_frontier_dim_lib_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="equal length"):
        pareto_frontier([], dimensions=("a", "b"), lower_is_better=(True,))


@pytest.mark.fast
def test_pareto_frontier_no_dimensions_raises() -> None:
    with pytest.raises(ValueError, match="at least one dimension"):
        pareto_frontier([], dimensions=(), lower_is_better=())


@pytest.mark.fast
def test_pareto_inverting_sense_inverts_frontier() -> None:
    # If we lie about the sense (claim lower-is-better for accuracy),
    # the cheap-low-accuracy point becomes the only winner.
    points = [
        _p("cheap_bad", cost=0.1, accuracy=0.2),
        _p("expensive_good", cost=1.0, accuracy=0.9),
    ]
    correct = pareto_frontier(points, dimensions=_DIMS, lower_is_better=(True, False))
    inverted = pareto_frontier(points, dimensions=_DIMS, lower_is_better=(True, True))
    assert {p["name"] for p in correct} == {"cheap_bad", "expensive_good"}
    # Both points are non-dominated under correct senses (one is cheaper,
    # the other more accurate). Inverting accuracy makes "cheap_bad"
    # dominate "expensive_good" on both dimensions.
    assert [p["name"] for p in inverted] == ["cheap_bad"]
