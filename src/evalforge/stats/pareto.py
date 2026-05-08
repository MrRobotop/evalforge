"""Pareto frontier helper for cost / latency / accuracy trade-offs.

A point ``A`` *dominates* a point ``B`` iff ``A`` is at least as good
as ``B`` on every dimension and strictly better on at least one. The
*Pareto frontier* is the set of points dominated by no other point —
the "you can't get more accuracy without paying more or being slower"
frontier.

The sense of each dimension matters and is non-default:

- ``cost_usd`` → lower is better.
- ``latency_ms`` → lower is better.
- ``execution_accuracy`` → higher is better.

``pareto_frontier`` takes ``lower_is_better: list[bool]`` aligned with
``dimensions``; the call site is forced to be explicit. A wrong sense
silently inverts the frontier — that's the kind of bug worth catching
at the API boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def is_dominated(
    point: dict[str, Any],
    others: Sequence[dict[str, Any]],
    *,
    dimensions: Sequence[str],
    lower_is_better: Sequence[bool],
) -> bool:
    """Return True iff some ``other`` dominates ``point``.

    Domination: ``other`` is at least as good on every dimension and
    strictly better on at least one.
    """
    if len(dimensions) != len(lower_is_better):
        raise ValueError(
            f"dimensions and lower_is_better must have equal length; "
            f"got {len(dimensions)} vs {len(lower_is_better)}"
        )

    p = [float(point[d]) for d in dimensions]
    for other in others:
        if other is point:
            continue
        q = [float(other[d]) for d in dimensions]
        all_at_least = True
        any_strictly = False
        for pv, qv, lib in zip(p, q, lower_is_better, strict=True):
            if lib:
                # Lower-is-better dimension: q better iff q < p.
                if qv > pv:
                    all_at_least = False
                    break
                if qv < pv:
                    any_strictly = True
            else:
                # Higher-is-better dimension: q better iff q > p.
                if qv < pv:
                    all_at_least = False
                    break
                if qv > pv:
                    any_strictly = True
        if all_at_least and any_strictly:
            return True
    return False


def pareto_frontier(
    points: Sequence[dict[str, Any]],
    *,
    dimensions: Sequence[str],
    lower_is_better: Sequence[bool],
) -> list[dict[str, Any]]:
    """Return the non-dominated subset of ``points`` (frontier).

    Order is preserved from the input. ``points`` is not mutated;
    duplicates (points with identical values on every dimension) are
    all retained since they're not strictly dominated by each other.
    """
    if len(dimensions) != len(lower_is_better):
        raise ValueError(
            f"dimensions and lower_is_better must have equal length; "
            f"got {len(dimensions)} vs {len(lower_is_better)}"
        )
    if not dimensions:
        raise ValueError("at least one dimension is required")

    out: list[dict[str, Any]] = []
    for p in points:
        if not is_dominated(
            p,
            points,
            dimensions=dimensions,
            lower_is_better=lower_is_better,
        ):
            out.append(p)
    return out
