"""Per-example metric contracts.

A *metric* is a callable that scores one (predicted_sql, gold_sql, db_path)
triple and returns a ``MetricResult``. Aggregation across a corpus —
including bootstrap confidence intervals — lives in the stats layer
(``src/evalforge/stats/``); the per-example contract here is intentionally
minimal so aggregators can slice failures by ``details.error_class``
without re-running queries.

Per-example score conventions:

- ``ExecutionAccuracy`` and ``ExactSetMatch`` are binary (0.0 or 1.0).
- ``ComponentMatch`` is continuous in [0, 1] (mean per-clause F1).

Aggregators that average these per-example scores produce a binomial
proportion (for binary metrics) or a sample mean (for continuous metrics);
the standard errors are different and the aggregator is responsible for
applying the right CI procedure.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict


class MetricResult(BaseModel):
    """The score and diagnostic detail for one (predicted, gold) pair."""

    score: float
    details: dict[str, Any] = {}

    model_config = ConfigDict(frozen=True)


@runtime_checkable
class Metric(Protocol):
    """Per-example metric callable contract.

    ``db_path`` is the absolute path to the SQLite database for the gold
    SQL. Metrics that don't need execution (ExactSetMatch, ComponentMatch)
    accept it for signature uniformity but ignore it.
    """

    name: str

    def __call__(self, predicted_sql: str, gold_sql: str, db_path: str) -> MetricResult:
        """Score ``predicted_sql`` against ``gold_sql`` and return a ``MetricResult``."""
        ...
