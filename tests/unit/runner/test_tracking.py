"""Tests for MLflow tracking helpers.

The MLflow file backend works against any local directory, so tests
write to ``tmp_path`` and then re-open the run via ``mlflow`` to
verify params/metrics/artifacts landed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalforge.runner.config import RunConfig
from evalforge.runner.result import Result
from evalforge.runner.tracking import (
    aggregate_metrics_for_logging,
    config_to_params,
    log_to_mlflow,
    stamp_results_with_run_id,
    write_results_jsonl,
)


def _result(**overrides: object) -> Result:
    defaults: dict[str, object] = {
        "example_id": "e1",
        "dataset_name": "spider",
        "db_id": "x",
        "model_id": "m1",
        "prompt_version": "generation.v1",
        "question": "q",
        "gold_sql": "SELECT 1",
        "raw_response": "SELECT 1",
        "predicted_sql": "SELECT 1",
        "input_tokens": 5,
        "output_tokens": 5,
        "cost_usd": 0.0001,
        "latency_ms": 1.0,
        "cached": False,
        "metric_scores": {"execution_accuracy": 1.0},
    }
    defaults.update(overrides)
    return Result(**defaults)


def _config(**overrides: object) -> RunConfig:
    base: dict[str, object] = {
        "name": "trace-test",
        "dataset": "spider",
        "models": ["m1", "m2"],
        "metrics": ["execution_accuracy"],
        "mlflow": {"enabled": True, "tracking_uri": "./mlruns", "experiment": "x"},
    }
    base.update(overrides)
    return RunConfig(**base)


@pytest.mark.fast
def test_write_results_jsonl_round_trips(tmp_path: Path) -> None:
    results = [
        _result(example_id="a", model_id="m1"),
        _result(example_id="b", model_id="m2"),
    ]
    out = write_results_jsonl(results, tmp_path / "results.jsonl")
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["example_id"] == "a"
    assert parsed[1]["model_id"] == "m2"


@pytest.mark.fast
def test_aggregate_metrics_for_logging_uses_slash_keys() -> None:
    results = [
        _result(model_id="m1", metric_scores={"execution_accuracy": 1.0}),
        _result(model_id="m1", example_id="e2", metric_scores={"execution_accuracy": 0.0}),
        _result(model_id="m2", metric_scores={"execution_accuracy": 1.0}),
    ]
    flat = aggregate_metrics_for_logging(results)
    assert flat["m1/execution_accuracy"] == 0.5
    assert flat["m2/execution_accuracy"] == 1.0
    assert flat["total_cost_usd"] == pytest.approx(0.0003)
    assert flat["cached_fraction"] == 0.0


@pytest.mark.fast
def test_aggregate_metrics_handles_empty_results() -> None:
    flat = aggregate_metrics_for_logging([])
    assert flat == {"total_cost_usd": 0.0, "cached_fraction": 0.0}


@pytest.mark.fast
def test_aggregate_cached_fraction() -> None:
    results = [
        _result(example_id="a", cached=True),
        _result(example_id="b", cached=True),
        _result(example_id="c", cached=False),
        _result(example_id="d", cached=False),
    ]
    flat = aggregate_metrics_for_logging(results)
    assert flat["cached_fraction"] == 0.5


@pytest.mark.fast
def test_config_to_params_flattens_with_string_values() -> None:
    cfg = _config(seed=99, sample_size=10, judges=["m:rubric.v1"])
    params = config_to_params(cfg)
    assert params["seed"] == "99"
    assert params["sample_size"] == "10"
    assert params["dataset"] == "spider"
    assert params["models"] == "m1,m2"
    assert params["judges"] == "m:rubric.v1"
    # Every value must be a string for MLflow.
    assert all(isinstance(v, str) for v in params.values())


@pytest.mark.fast
def test_log_to_mlflow_returns_none_when_disabled(tmp_path: Path) -> None:
    cfg = _config(mlflow={"enabled": False})
    results = [_result()]
    jsonl = write_results_jsonl(results, tmp_path / "r.jsonl")
    assert log_to_mlflow(config=cfg, results=results, results_jsonl_path=jsonl) is None


@pytest.mark.fast
def test_log_to_mlflow_writes_run_when_enabled(tmp_path: Path) -> None:
    import mlflow

    cfg = _config(
        mlflow={
            "enabled": True,
            "tracking_uri": str(tmp_path / "mlruns"),
            "experiment": "test-exp",
        },
    )
    results = [_result()]
    jsonl = write_results_jsonl(results, tmp_path / "r.jsonl")

    run_id = log_to_mlflow(config=cfg, results=results, results_jsonl_path=jsonl)
    assert isinstance(run_id, str) and run_id

    # Independently re-open the run via MLflow's own API to verify the
    # logged data — this is the strongest test of "did MLflow really see
    # what we logged".
    mlflow.set_tracking_uri(str(tmp_path / "mlruns"))
    run = mlflow.get_run(run_id)
    assert run.data.params["name"] == "trace-test"
    assert run.data.params["dataset"] == "spider"
    assert run.data.metrics["m1/execution_accuracy"] == pytest.approx(1.0)
    assert run.data.metrics["total_cost_usd"] == pytest.approx(0.0001)


@pytest.mark.fast
def test_stamp_results_with_run_id_returns_new_list() -> None:
    results = [_result(example_id="a"), _result(example_id="b")]
    stamped = stamp_results_with_run_id(results, run_id="abc123", run_name="trace-test")
    assert all(r.run_id == "abc123" for r in stamped)
    assert all(r.run_name == "trace-test" for r in stamped)
    # Original list must be unchanged (Result is frozen).
    assert all(r.run_id == "" for r in results)
