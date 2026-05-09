"""Tests for RunConfig and load_run_config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from evalforge.runner.config import (
    SUPPORTED_METRICS,
    MLflowConfig,
    RunConfig,
    load_run_config,
)


def _minimal_dict(**overrides: object) -> dict[str, object]:
    base = {
        "name": "test",
        "dataset": "spider",
        "models": ["gpt-4o-mini"],
        "metrics": ["execution_accuracy"],
    }
    base.update(overrides)
    return base


@pytest.mark.fast
def test_minimal_config_validates() -> None:
    cfg = RunConfig(**_minimal_dict())
    assert cfg.name == "test"
    assert cfg.seed == 42
    assert cfg.sample_size is None
    assert cfg.prompt_version == "generation.v1"
    assert cfg.timeout_s == 30.0
    assert isinstance(cfg.mlflow, MLflowConfig)


@pytest.mark.fast
def test_unknown_prompt_version_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown prompt_version"):
        RunConfig(**_minimal_dict(prompt_version="not.a.real.version"))


@pytest.mark.fast
def test_unsupported_metric_rejected() -> None:
    with pytest.raises(ValidationError, match="unsupported metrics"):
        RunConfig(**_minimal_dict(metrics=["execution_accuracy", "made_up_metric"]))


@pytest.mark.fast
def test_supported_metrics_set_matches_metric_names() -> None:
    # Locks the orchestrator's contract: any metric name in SUPPORTED_METRICS
    # must have a corresponding metric class in evalforge.metrics.
    assert SUPPORTED_METRICS == {
        "execution_accuracy",
        "exact_set_match",
        "component_match",
        "pass_rate",
    }


@pytest.mark.fast
def test_adversarial_dataset_requires_path() -> None:
    with pytest.raises(ValidationError, match="adversarial_path"):
        RunConfig(**_minimal_dict(dataset="adversarial"))


@pytest.mark.fast
def test_adversarial_path_without_adversarial_dataset_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="adversarial_path is only valid"):
        RunConfig(**_minimal_dict(adversarial_path=str(tmp_path / "x.jsonl")))


@pytest.mark.fast
def test_judge_spec_must_have_colon() -> None:
    with pytest.raises(ValidationError, match="model_id:prompt_version"):
        RunConfig(**_minimal_dict(judges=["bad-no-colon"]))


@pytest.mark.fast
def test_judge_spec_unknown_prompt_version_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown prompt_version"):
        RunConfig(**_minimal_dict(judges=["gpt-4o-mini:not.real.v1"]))


@pytest.mark.fast
def test_judge_spec_with_known_prompt_version_accepted() -> None:
    cfg = RunConfig(**_minimal_dict(judges=["gpt-4o-mini:rubric.v1"]))
    assert cfg.judges == ["gpt-4o-mini:rubric.v1"]


@pytest.mark.fast
def test_judge_spec_with_colon_in_model_id() -> None:
    # ollama/qwen2.5-coder:32b has a colon in model_id; rpartition at the
    # last colon must split as expected.
    cfg = RunConfig(**_minimal_dict(judges=["ollama/qwen2.5-coder:32b:rubric.v1"]))
    assert cfg.judges == ["ollama/qwen2.5-coder:32b:rubric.v1"]


@pytest.mark.fast
def test_models_list_must_be_non_empty() -> None:
    with pytest.raises(ValidationError):
        RunConfig(**_minimal_dict(models=[]))


@pytest.mark.fast
def test_metrics_list_must_be_non_empty() -> None:
    with pytest.raises(ValidationError):
        RunConfig(**_minimal_dict(metrics=[]))


@pytest.mark.fast
def test_unknown_top_level_field_rejected() -> None:
    with pytest.raises(ValidationError):
        RunConfig(**_minimal_dict(typo_field=123))


@pytest.mark.fast
def test_unknown_mlflow_field_rejected() -> None:
    with pytest.raises(ValidationError):
        RunConfig(**_minimal_dict(mlflow={"enabled": True, "weird_field": 1}))


@pytest.mark.fast
def test_sample_size_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="sample_size"):
        RunConfig(**_minimal_dict(sample_size=0))
    with pytest.raises(ValidationError, match="sample_size"):
        RunConfig(**_minimal_dict(sample_size=-3))


@pytest.mark.fast
def test_load_run_config_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(_minimal_dict(name="from_yaml")))
    cfg = load_run_config(path)
    assert cfg.name == "from_yaml"


@pytest.mark.fast
def test_load_run_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run config not found"):
        load_run_config(tmp_path / "no.yaml")


@pytest.mark.fast
def test_load_run_config_non_dict_yaml_raises(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="did not parse to a dict"):
        load_run_config(path)


@pytest.mark.fast
def test_mlflow_defaults() -> None:
    cfg = RunConfig(**_minimal_dict())
    assert cfg.mlflow.enabled is True
    assert cfg.mlflow.tracking_uri == "./mlruns"
    assert cfg.mlflow.experiment == "text-to-sql"


@pytest.mark.fast
def test_mlflow_can_be_disabled() -> None:
    cfg = RunConfig(**_minimal_dict(mlflow={"enabled": False}))
    assert cfg.mlflow.enabled is False
