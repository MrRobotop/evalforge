"""MLflow tracking for orchestrator runs.

Thin wrapper that takes a ``RunConfig`` + ``list[Result]`` and logs:

- Config fields as run params (one entry per scalar field).
- Aggregate per-(model, metric) means as run metrics, plus
  ``total_cost_usd`` and ``cached_fraction`` as top-level metrics.
- Per-example results JSONL as a run artifact (the audit trail).
- The original config YAML if a path is provided.

When ``MLflowConfig.enabled`` is ``False`` the tracker still writes the
JSONL artifact to disk locally — the audit trail isn't optional, the
*upload* is. This separation means evals run cleanly in CI without a
tracking server.
"""

from __future__ import annotations

import json
from pathlib import Path

from evalforge.runner.config import RunConfig
from evalforge.runner.result import Result, aggregate_metric_scores, total_cost_usd


def write_results_jsonl(results: list[Result], path: Path | str) -> Path:
    """Persist results to a sorted-by-(model, example) JSONL file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        for r in results:
            f.write(json.dumps(r.model_dump(), default=str) + "\n")
    return p


def aggregate_metrics_for_logging(results: list[Result]) -> dict[str, float]:
    """Flatten per-(model, metric) aggregates into MLflow-friendly keys.

    Keys look like ``"<model_id>/<metric_name>"`` so the MLflow UI's
    metrics tab can plot them as parallel series. Also emits
    ``"total_cost_usd"`` and ``"cached_fraction"``.
    """
    out: dict[str, float] = {}
    agg = aggregate_metric_scores(results)
    for (model_id, metric_name), summary in agg.items():
        out[f"{model_id}/{metric_name}"] = float(summary["mean"])
    out["total_cost_usd"] = float(total_cost_usd(results))
    if results:
        out["cached_fraction"] = sum(1 for r in results if r.cached) / len(results)
    else:
        out["cached_fraction"] = 0.0
    return out


def config_to_params(config: RunConfig) -> dict[str, str]:
    """Flatten the config into MLflow params (string-typed)."""
    return {
        "name": config.name,
        "seed": str(config.seed),
        "sample_size": str(config.sample_size),
        "dataset": config.dataset,
        "adversarial_path": str(config.adversarial_path) if config.adversarial_path else "",
        "models": ",".join(config.models),
        "prompt_version": config.prompt_version,
        "metrics": ",".join(config.metrics),
        "judges": ",".join(config.judges) if config.judges else "",
        "timeout_s": str(config.timeout_s),
    }


def log_to_mlflow(
    *,
    config: RunConfig,
    results: list[Result],
    results_jsonl_path: Path,
    config_yaml_path: Path | None = None,
) -> str | None:
    """Open an MLflow run, log params/metrics/artifacts; return run_id.

    Returns ``None`` if MLflow is disabled in the config — the caller
    can use that signal to skip downstream MLflow-only behavior. All
    side effects of *running* the orchestrator already happened before
    this is called; this layer is pure persistence.
    """
    if not config.mlflow.enabled:
        return None

    import mlflow  # heavy import, deferred

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment)

    with mlflow.start_run(run_name=config.name) as active:
        mlflow.log_params(config_to_params(config))
        mlflow.log_metrics(aggregate_metrics_for_logging(results))
        mlflow.log_artifact(str(results_jsonl_path))
        if config_yaml_path is not None and Path(config_yaml_path).exists():
            mlflow.log_artifact(str(config_yaml_path))
        return active.info.run_id


def stamp_results_with_run_id(results: list[Result], *, run_id: str, run_name: str) -> list[Result]:
    """Return a new list with run_id/run_name copied onto every Result."""
    return [r.model_copy(update={"run_id": run_id, "run_name": run_name}) for r in results]
