"""Execution Accuracy (EA) — the headline text-to-SQL metric.

EA scores 1.0 iff the predicted SQL's result set is *equivalent* to the
gold SQL's result set under :func:`evalforge.execution.results_equivalent`,
0.0 otherwise. Equivalence is multiset-based when the gold SQL has no
top-level ``ORDER BY``, positional otherwise (Phase-1 contract).

The per-example ``MetricResult.details`` carries enough detail for an
aggregator to slice failures by category without re-running the queries:

- ``error_class``: ``None`` on success; one of ``"predicted_timeout"``,
  ``"predicted_error"``, ``"gold_timeout"``, ``"gold_error"``, ``"wrong"``.
  Predicted-side errors take precedence over gold-side errors because the
  gold-error case is a *benchmark* problem, not a model problem; if both
  occur, the predicted-side classification is what matters for the score.
- ``predicted_error`` / ``gold_error``: full error strings for diagnosis.
- ``predicted_timed_out`` / ``gold_timed_out``: bools.
- ``predicted_latency_ms`` / ``gold_latency_ms``: per-side wall-clock.
- ``equivalence_reason``: the comparator's human-readable explanation
  whenever ``error_class == "wrong"``.
"""

from __future__ import annotations

from pathlib import Path

from evalforge.execution import QueryResult, execute, results_equivalent
from evalforge.metrics.base import MetricResult


def _classify(pred: QueryResult, gold: QueryResult, equivalent: bool) -> str | None:
    if equivalent:
        return None
    if pred.timed_out:
        return "predicted_timeout"
    if pred.error is not None:
        return "predicted_error"
    if gold.timed_out:
        return "gold_timeout"
    if gold.error is not None:
        return "gold_error"
    return "wrong"


class ExecutionAccuracyMetric:
    """Binary execution-accuracy metric.

    Construct once per evaluation; the same instance is safe to reuse
    across examples (no mutable state).
    """

    name = "execution_accuracy"

    def __init__(self, *, timeout_s: float = 30.0) -> None:
        self._timeout_s = timeout_s

    def __call__(self, predicted_sql: str, gold_sql: str, db_path: str | Path) -> MetricResult:
        """Execute both queries and score 1.0 iff their result sets are equivalent."""
        pred = execute(db_path, predicted_sql, timeout_s=self._timeout_s)
        gold = execute(db_path, gold_sql, timeout_s=self._timeout_s)
        report = results_equivalent(pred, gold, gold_sql=gold_sql)
        score = 1.0 if report.equivalent else 0.0
        details = {
            "error_class": _classify(pred, gold, report.equivalent),
            "predicted_error": pred.error,
            "gold_error": gold.error,
            "predicted_timed_out": pred.timed_out,
            "gold_timed_out": gold.timed_out,
            "predicted_latency_ms": pred.elapsed_ms,
            "gold_latency_ms": gold.elapsed_ms,
            "equivalence_reason": report.reason,
        }
        return MetricResult(score=score, details=details)
