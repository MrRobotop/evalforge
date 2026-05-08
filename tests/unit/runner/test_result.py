"""Tests for Result + aggregation helpers."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from evalforge.runner.result import Result, aggregate_metric_scores, total_cost_usd


def _result(**overrides: object) -> Result:
    defaults: dict[str, object] = {
        "example_id": "spider_x_0001",
        "dataset_name": "spider",
        "db_id": "x",
        "model_id": "gpt-4o-mini",
        "prompt_version": "generation.v1",
        "question": "q",
        "gold_sql": "SELECT 1",
        "raw_response": "SELECT 1",
        "predicted_sql": "SELECT 1",
        "input_tokens": 50,
        "output_tokens": 10,
        "cost_usd": 0.0001,
        "latency_ms": 12.5,
        "cached": False,
        "metric_scores": {"execution_accuracy": 1.0},
    }
    defaults.update(overrides)
    return Result(**defaults)


@pytest.mark.fast
def test_result_round_trip() -> None:
    r = _result()
    assert Result.model_validate(r.model_dump()) == r


@pytest.mark.fast
def test_result_is_frozen() -> None:
    r = _result()
    with pytest.raises(ValidationError):
        r.predicted_sql = "tampered"  # type: ignore[misc]


@pytest.mark.fast
def test_result_cost_can_be_none() -> None:
    r = _result(cost_usd=None)
    assert r.cost_usd is None


@pytest.mark.fast
def test_aggregate_metric_scores_groups_by_model_and_metric() -> None:
    results = [
        _result(
            model_id="m1",
            example_id="e1",
            metric_scores={"execution_accuracy": 1.0, "exact_set_match": 1.0},
        ),
        _result(
            model_id="m1",
            example_id="e2",
            metric_scores={"execution_accuracy": 0.0, "exact_set_match": 1.0},
        ),
        _result(
            model_id="m2",
            example_id="e1",
            metric_scores={"execution_accuracy": 1.0, "exact_set_match": 0.0},
        ),
    ]
    agg = aggregate_metric_scores(results)
    assert agg[("m1", "execution_accuracy")] == {"mean": 0.5, "n": 2}
    assert agg[("m1", "exact_set_match")] == {"mean": 1.0, "n": 2}
    assert agg[("m2", "execution_accuracy")] == {"mean": 1.0, "n": 1}


@pytest.mark.fast
def test_aggregate_metric_scores_empty_input() -> None:
    assert aggregate_metric_scores([]) == {}


@pytest.mark.fast
def test_total_cost_skips_none() -> None:
    results = [
        _result(cost_usd=0.001),
        _result(cost_usd=None),
        _result(cost_usd=0.002),
    ]
    assert total_cost_usd(results) == pytest.approx(0.003)


@pytest.mark.fast
def test_total_cost_all_none_is_zero() -> None:
    results = [_result(cost_usd=None), _result(cost_usd=None)]
    assert total_cost_usd(results) == 0.0


@pytest.mark.fast
def test_result_carries_per_metric_details() -> None:
    r = _result(
        metric_details={
            "execution_accuracy": {"error_class": None, "equivalence_reason": None},
            "exact_set_match": {"predicted_canonical": "select 1"},
        },
    )
    assert r.metric_details["execution_accuracy"]["error_class"] is None
    assert r.metric_details["exact_set_match"]["predicted_canonical"] == "select 1"


@pytest.mark.fast
def test_result_carries_judge_verdicts_as_dicts() -> None:
    r = _result(
        judge_verdicts=[
            {"correct": True, "judge_id": "gpt-4o-mini+rubric.v1"},
            {"correct": None, "judge_id": "claude-haiku-4-5+rubric.v1"},
        ],
    )
    assert len(r.judge_verdicts) == 2
    assert r.judge_verdicts[0]["correct"] is True
    assert r.judge_verdicts[1]["correct"] is None
