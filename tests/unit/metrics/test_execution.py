"""Unit tests for ExecutionAccuracyMetric.

Tests run against the committed tiny.sqlite fixture (3 users, 3 products,
3 orders) so they exercise the real Phase-1 sandbox + comparator stack
without monkey-patching either layer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from evalforge.metrics.execution import ExecutionAccuracyMetric

FIXTURE_DB = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"


@pytest.fixture
def metric() -> ExecutionAccuracyMetric:
    return ExecutionAccuracyMetric()


@pytest.mark.fast
def test_identical_sql_scores_one(metric: ExecutionAccuracyMetric) -> None:
    sql = "SELECT count(*) FROM users"
    result = metric(sql, sql, {"db_path": str(FIXTURE_DB)})
    assert result.score == 1.0
    assert result.details["error_class"] is None
    assert result.details["predicted_error"] is None
    assert result.details["gold_error"] is None


@pytest.mark.fast
def test_semantically_equivalent_different_syntax_scores_one(
    metric: ExecutionAccuracyMetric,
) -> None:
    # Same column name (forced via alias) but different predicate styles
    # producing identical row content.
    pred = "SELECT id FROM users WHERE id IN (1, 2, 3)"
    gold = "SELECT id FROM users WHERE id BETWEEN 1 AND 3"
    assert metric(pred, gold, {"db_path": str(FIXTURE_DB)}).score == 1.0


@pytest.mark.fast
def test_wrong_rows_scores_zero_with_wrong_class(
    metric: ExecutionAccuracyMetric,
) -> None:
    pred = "SELECT count(*) FROM products"  # returns 3
    gold = "SELECT count(*) FROM users WHERE age > 1000"  # returns 0
    result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
    assert result.score == 0.0
    assert result.details["error_class"] == "wrong"
    assert result.details["equivalence_reason"]  # populated


@pytest.mark.fast
def test_predicted_syntax_error_scores_zero_with_predicted_error_class(
    metric: ExecutionAccuracyMetric,
) -> None:
    pred = "SLECT count(*) FROM users"  # typo
    gold = "SELECT count(*) FROM users"
    result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
    assert result.score == 0.0
    assert result.details["error_class"] == "predicted_error"
    assert result.details["predicted_error"]
    assert result.details["gold_error"] is None


@pytest.mark.fast
def test_gold_error_with_valid_predicted_classed_as_gold_error(
    metric: ExecutionAccuracyMetric,
) -> None:
    pred = "SELECT count(*) FROM users"
    gold = "SLECT count(*) FROM users"  # broken benchmark example
    result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
    assert result.score == 0.0
    assert result.details["error_class"] == "gold_error"
    assert result.details["gold_error"]
    assert result.details["predicted_error"] is None


@pytest.mark.fast
def test_both_errored_classified_as_predicted_error_first(
    metric: ExecutionAccuracyMetric,
) -> None:
    # Predicted-side classification takes precedence per docstring.
    pred = "SLECT 1"
    gold = "SLECT 2"
    result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
    assert result.score == 0.0
    assert result.details["error_class"] == "predicted_error"


@pytest.mark.fast
def test_order_by_in_gold_makes_row_order_significant(
    metric: ExecutionAccuracyMetric,
) -> None:
    gold = "SELECT id FROM users ORDER BY id"
    pred = "SELECT id FROM users ORDER BY id DESC"
    result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
    assert result.score == 0.0


@pytest.mark.fast
def test_no_order_by_treats_rows_as_multiset(
    metric: ExecutionAccuracyMetric,
) -> None:
    # Without ORDER BY in gold, multiset equivalence applies; the two
    # queries return the same set of rows, possibly in different orders.
    gold = "SELECT id FROM users"
    pred = "SELECT id FROM users WHERE id > 0"
    assert metric(pred, gold, {"db_path": str(FIXTURE_DB)}).score == 1.0


@pytest.mark.fast
def test_score_is_strictly_binary(metric: ExecutionAccuracyMetric) -> None:
    # Type stability: aggregators rely on score being exactly 0.0 or 1.0.
    for pred, gold in [
        ("SELECT 1", "SELECT 1"),
        ("SELECT 1", "SELECT 2"),
    ]:
        result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
        assert result.score in (0.0, 1.0)


@pytest.mark.fast
def test_metric_name_is_set() -> None:
    assert ExecutionAccuracyMetric.name == "execution_accuracy"


@pytest.mark.fast
def test_latency_fields_populated(metric: ExecutionAccuracyMetric) -> None:
    result = metric("SELECT 1", "SELECT 1", {"db_path": str(FIXTURE_DB)})
    assert result.details["predicted_latency_ms"] > 0
    assert result.details["gold_latency_ms"] > 0


@pytest.mark.fast
def test_predicted_timeout_classified_as_predicted_timeout() -> None:
    # 0.05s timeout against a 10-billion-row scan; sandbox interrupts.
    metric = ExecutionAccuracyMetric(timeout_s=0.05)
    pred = "SELECT count(*) FROM range(0, 10000000000)"
    gold = "SELECT count(*) FROM users"
    result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
    assert result.score == 0.0
    assert result.details["error_class"] == "predicted_timeout"
    assert result.details["predicted_timed_out"] is True


@pytest.mark.fast
def test_gold_timeout_with_valid_predicted_classed_as_gold_timeout() -> None:
    # Broken benchmark scenario: predicted finishes fine but the gold SQL
    # itself times out. Aggregators rely on this distinct error_class to
    # surface dataset-quality issues separately from model errors.
    metric = ExecutionAccuracyMetric(timeout_s=0.05)
    pred = "SELECT count(*) FROM users"
    gold = "SELECT count(*) FROM range(0, 10000000000)"
    result = metric(pred, gold, {"db_path": str(FIXTURE_DB)})
    assert result.score == 0.0
    assert result.details["error_class"] == "gold_timeout"
    assert result.details["gold_timed_out"] is True
    assert result.details["predicted_timed_out"] is False
