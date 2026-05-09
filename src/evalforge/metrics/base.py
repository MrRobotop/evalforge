"""Per-example metric contracts.

A *metric* is a callable that scores one ``(prediction, gold, ctx)``
triple and returns a ``MetricResult``. Aggregation across a corpus —
including bootstrap confidence intervals — lives in the stats layer
(``src/evalforge/stats/``); the per-example contract here is intentionally
minimal so aggregators can slice failures by ``details.error_class``
without re-running queries.

Per-example score conventions:

- ``ExecutionAccuracy``, ``ExactSetMatch``, and ``PassRate`` are binary
  (0.0 or 1.0).
- ``ComponentMatch`` is continuous in [0, 1] (mean per-clause F1).

Aggregators that average these per-example scores produce a binomial
proportion (for binary metrics) or a sample mean (for continuous metrics);
the standard errors are different and the aggregator is responsible for
applying the right CI procedure.

The ``ctx`` parameter (Phase 12) is a domain-specific bag of extras the
metric needs but the protocol shouldn't know about. SQL metrics read
``ctx["db_path"]``; the ``pass_rate`` metric for HumanEval reads
``ctx["test_code"]`` and ``ctx["entry_point"]``. Keeping ``ctx`` outside
the type signature avoids leaking domain quirks into the contract while
still giving each metric what it needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict


class MetricResult(BaseModel):
    """The score and diagnostic detail for one ``(prediction, gold)`` pair."""

    score: float
    details: dict[str, Any] = {}

    model_config = ConfigDict(frozen=True)


@runtime_checkable
class Metric(Protocol):
    """Per-example metric callable contract.

    ``ctx`` carries domain-specific extras (e.g. ``db_path`` for SQL
    metrics, ``test_code`` + ``entry_point`` for HumanEval). Metrics
    that don't need any extras accept ``ctx`` for signature uniformity
    and ignore it.
    """

    name: str

    def __call__(
        self,
        prediction: str,
        gold: str,
        ctx: Mapping[str, Any],
    ) -> MetricResult:
        """Score ``prediction`` against ``gold`` and return a ``MetricResult``."""
        ...
