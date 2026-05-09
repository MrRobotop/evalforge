"""Pydantic-validated YAML config for an evalforge run.

The config is the single source of truth for one experiment. The
orchestrator never reads ad-hoc kwargs; everything goes through this
shape so the same YAML on disk produces the same MLflow run on any
machine.

Schema (matches ``configs/experiments/baseline.yaml``)::

    name: baseline
    seed: 42
    sample_size: 100               # null = all examples
    dataset: spider                # spider | bird | adversarial
    adversarial_path: null         # required iff dataset == 'adversarial'
    models:
      - claude-haiku-4-5-20251001
      - gpt-4o-mini
    prompt_version: generation.v1
    metrics:
      - execution_accuracy
      - exact_set_match
      - component_match
    judges: []                     # ['model_id:prompt_version', ...]
    timeout_s: 30.0
    mlflow:
      enabled: true
      tracking_uri: ./mlruns
      experiment: text-to-sql

Cross-field validation: ``adversarial_path`` is required iff the
dataset is ``"adversarial"``; the loader raises early so a bad config
fails before any model call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalforge.judges.prompts import ALL_PROMPTS
from evalforge.runner.prompts import ALL_GENERATION_PROMPTS

SUPPORTED_METRICS: frozenset[str] = frozenset(
    {"execution_accuracy", "exact_set_match", "component_match", "pass_rate"}
)


class MLflowConfig(BaseModel):
    """MLflow tracking section of a ``RunConfig``."""

    enabled: bool = True
    tracking_uri: str = "./mlruns"
    experiment: str = "text-to-sql"

    model_config = ConfigDict(extra="forbid")


class RunConfig(BaseModel):
    """One experiment's full specification."""

    name: str
    seed: int = 42
    sample_size: int | None = None
    dataset: Literal["spider", "bird", "adversarial", "humaneval"]
    adversarial_path: Path | None = None
    models: list[str] = Field(min_length=1)
    prompt_version: str = "generation.v1"
    metrics: list[str] = Field(min_length=1)
    judges: list[str] = []
    timeout_s: float = 30.0
    mlflow: MLflowConfig = MLflowConfig()

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> RunConfig:
        if self.prompt_version not in ALL_GENERATION_PROMPTS:
            raise ValueError(
                f"unknown prompt_version {self.prompt_version!r}; "
                f"choices: {sorted(ALL_GENERATION_PROMPTS)}"
            )
        unknown_metrics = set(self.metrics) - SUPPORTED_METRICS
        if unknown_metrics:
            raise ValueError(
                f"unsupported metrics: {sorted(unknown_metrics)}; "
                f"choices: {sorted(SUPPORTED_METRICS)}"
            )
        for spec in self.judges:
            if ":" not in spec:
                raise ValueError(f"judge spec {spec!r} must look like 'model_id:prompt_version'")
            _model_id, _, prompt_v = spec.rpartition(":")
            if prompt_v not in ALL_PROMPTS:
                raise ValueError(
                    f"judge spec {spec!r} references unknown prompt_version "
                    f"{prompt_v!r}; choices: {sorted(ALL_PROMPTS)}"
                )
        if self.dataset == "adversarial" and self.adversarial_path is None:
            raise ValueError(
                "dataset='adversarial' requires adversarial_path to point at "
                "the JSONL file (typically data/adversarial/spider_adversarial.jsonl)"
            )
        if self.dataset != "adversarial" and self.adversarial_path is not None:
            raise ValueError("adversarial_path is only valid when dataset='adversarial'")
        if self.sample_size is not None and self.sample_size <= 0:
            raise ValueError("sample_size must be a positive integer or null")
        return self


def load_run_config(path: Path | str) -> RunConfig:
    """Read and validate a YAML config from disk."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"run config not found at {p}")
    raw = yaml.safe_load(p.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{p} did not parse to a dict")
    return RunConfig.model_validate(raw)
