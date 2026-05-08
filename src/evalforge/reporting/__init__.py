"""Reporting layer — SVG plot helpers and (later) HTML report renderers."""

from evalforge.reporting.plots import (
    plot_judge_agreement_matrix,
    plot_metric_with_ci,
    plot_pareto,
)

__all__ = [
    "plot_judge_agreement_matrix",
    "plot_metric_with_ci",
    "plot_pareto",
]
