"""Tests for MetricResult and the Metric protocol."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evalforge.metrics.base import Metric, MetricResult


@pytest.mark.fast
def test_metric_result_round_trip() -> None:
    r = MetricResult(score=1.0, details={"error_class": None, "row_count": 5})
    assert MetricResult.model_validate(r.model_dump()) == r


@pytest.mark.fast
def test_metric_result_defaults_empty_details() -> None:
    r = MetricResult(score=0.0)
    assert r.details == {}


@pytest.mark.fast
def test_metric_result_is_frozen() -> None:
    r = MetricResult(score=0.5)
    with pytest.raises(ValidationError):
        r.score = 1.0  # type: ignore[misc]


@pytest.mark.fast
def test_metric_protocol_runtime_check() -> None:
    class _Stub:
        name = "stub"

        def __call__(self, predicted_sql: str, gold_sql: str, db_path: str) -> MetricResult:
            return MetricResult(score=1.0)

    assert isinstance(_Stub(), Metric)


@pytest.mark.fast
def test_metric_protocol_rejects_callable_without_name() -> None:
    class _Bad:
        def __call__(self, predicted_sql: str, gold_sql: str, db_path: str) -> MetricResult:
            return MetricResult(score=1.0)

    # No `name` attribute → Protocol check fails.
    assert not isinstance(_Bad(), Metric)
