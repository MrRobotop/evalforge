"""Cost guardrail for orchestrator runs.

A guardrail wraps the orchestrator's ``on_progress`` callback and
raises ``CostBudgetExceeded`` when the running cost crosses the
limit. Aborting *mid-run* (rather than checking after the fact)
limits the damage from a runaway: an unbounded run that should have
cost $1 stops at exactly $1.

The guardrail composes with other progress callbacks: if you want
both a Rich progress bar and a guardrail, wrap them with
``compose_callbacks``.
"""

from __future__ import annotations

from collections.abc import Callable

ProgressCallback = Callable[[int, int, float], None]


class CostBudgetExceeded(RuntimeError):  # noqa: N818 — domain-specific name reads better than ...Error
    """Raised when a run's cumulative cost crosses ``max_cost_usd``."""

    def __init__(self, *, spent: float, limit: float, completed: int) -> None:
        super().__init__(
            f"cost ${spent:.4f} exceeded limit ${limit:.4f} after {completed} examples"
        )
        self.spent = spent
        self.limit = limit
        self.completed = completed


def make_guardrail(*, max_cost_usd: float) -> ProgressCallback:
    """Return a progress callback that raises when cost exceeds the limit.

    ``max_cost_usd`` must be positive; non-positive values disable the
    guardrail (returning a no-op) so the CLI can pass ``0`` or a
    negative sentinel to mean "no limit" without conditional plumbing.
    """
    if max_cost_usd <= 0:
        return _noop

    def _check(completed: int, total: int, cost: float) -> None:
        if cost > max_cost_usd:
            raise CostBudgetExceeded(spent=cost, limit=max_cost_usd, completed=completed)

    return _check


def compose_callbacks(*callbacks: ProgressCallback | None) -> ProgressCallback:
    """Compose multiple progress callbacks into one.

    Each non-``None`` callback fires in order; if one raises, the
    remaining ones don't run (so the guardrail fires before the
    progress bar updates with the over-limit cost, keeping the UI
    truthful).
    """
    actives = [cb for cb in callbacks if cb is not None]

    def _fire(completed: int, total: int, cost: float) -> None:
        for cb in actives:
            cb(completed, total, cost)

    return _fire


def _noop(completed: int, total: int, cost: float) -> None:
    pass
