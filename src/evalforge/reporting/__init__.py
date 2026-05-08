"""Reporting layer — SVG plots, dashboard data layer, Streamlit pages."""

from evalforge.reporting.data import (
    SMALL_N_THRESHOLD,
    CostQualityPoint,
    ModelComparison,
    ModelMetricSummary,
    RegressionDelta,
    compare_models,
    cost_quality_points,
    filter_results,
    is_binary_metric,
    judge_agreement_matrix,
    load_results_jsonl,
    regression_diff,
    summarize_model_metric,
    summarize_run,
)
from evalforge.reporting.plots import (
    plot_judge_agreement_matrix,
    plot_metric_with_ci,
    plot_pareto,
)

__all__ = [
    "SMALL_N_THRESHOLD",
    "CostQualityPoint",
    "ModelComparison",
    "ModelMetricSummary",
    "RegressionDelta",
    "compare_models",
    "cost_quality_points",
    "filter_results",
    "is_binary_metric",
    "judge_agreement_matrix",
    "load_results_jsonl",
    "plot_judge_agreement_matrix",
    "plot_metric_with_ci",
    "plot_pareto",
    "regression_diff",
    "summarize_model_metric",
    "summarize_run",
]
