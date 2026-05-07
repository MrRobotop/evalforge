"""Unit tests for the result-equivalence comparator."""

from __future__ import annotations

import pytest

from evalforge.execution.compare import EquivalenceReport, results_equivalent
from evalforge.execution.sandbox import QueryResult


def _make(
    rows: tuple[tuple[object, ...], ...] = (),
    columns: tuple[str, ...] = (),
    *,
    error: str | None = None,
) -> QueryResult:
    return QueryResult(
        rows=rows,
        columns=columns,
        row_count=len(rows),
        elapsed_ms=1.0,
        error=error,
    )


@pytest.mark.fast
def test_identical_results_are_equivalent() -> None:
    pred = _make(((1, "Ada"), (2, "Bo")), ("id", "name"))
    gold = _make(((1, "Ada"), (2, "Bo")), ("id", "name"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, name FROM users ORDER BY id")

    assert isinstance(report, EquivalenceReport)
    assert report.equivalent is True
    assert report.reason is None
