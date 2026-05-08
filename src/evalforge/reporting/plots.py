"""SVG plot helpers for evalforge reports.

All plots write **SVG** by default. SVGs version-control cleanly,
scale to any resolution, and embed in markdown READMEs without
quality loss. PNG would force pixel-level decisions and produce noisy
diffs in git.

Plotting is intentionally a thin layer — the *numbers* are the
deliverable; the plots are visualizations of pre-computed numbers.
Each helper takes already-aggregated data and writes one figure.

The matplotlib backend is forced to ``Agg`` so plots render in
headless environments (CI, server processes) without an X display.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evalforge.stats.pareto import pareto_frontier


def plot_pareto(
    points: Sequence[dict[str, object]],
    *,
    save_path: Path | str,
    x_dim: str = "cost_usd",
    y_dim: str = "execution_accuracy",
    label_field: str = "model_id",
    title: str = "Cost / Accuracy Pareto Frontier",
) -> Path:
    """Scatter of ``(x_dim, y_dim)`` with a frontier line through the
    non-dominated subset.

    Assumes ``x_dim`` is lower-is-better (cost, latency) and ``y_dim``
    is higher-is-better (accuracy). Each point's label comes from
    ``label_field``; the frontier line is sorted by ``x_dim`` so it
    plots monotonically.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    xs = [float(p[x_dim]) for p in points]
    ys = [float(p[y_dim]) for p in points]
    ax.scatter(xs, ys, s=60, zorder=3)
    for p, x, y in zip(points, xs, ys, strict=True):
        ax.annotate(
            str(p.get(label_field, "")),
            (x, y),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
        )

    front = pareto_frontier(points, dimensions=(x_dim, y_dim), lower_is_better=(True, False))
    front_sorted = sorted(front, key=lambda p: float(p[x_dim]))
    if len(front_sorted) >= 2:
        ax.plot(
            [float(p[x_dim]) for p in front_sorted],
            [float(p[y_dim]) for p in front_sorted],
            "--",
            color="C1",
            label="Pareto frontier",
            zorder=2,
        )
        ax.legend()

    ax.set_xlabel(x_dim)
    ax.set_ylabel(y_dim)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    return out


def plot_metric_with_ci(
    rows: Sequence[dict[str, object]],
    *,
    save_path: Path | str,
    label_field: str = "model_id",
    mean_field: str = "mean",
    lo_field: str = "lo",
    hi_field: str = "hi",
    title: str = "Metric with 95% CI",
    ylabel: str = "score",
) -> Path:
    """Bar plot with asymmetric error bars from per-row CI bounds."""
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [str(r[label_field]) for r in rows]
    means = [float(r[mean_field]) for r in rows]
    los = [float(r[lo_field]) for r in rows]
    his = [float(r[hi_field]) for r in rows]
    yerr_lo = [m - lo for m, lo in zip(means, los, strict=True)]
    yerr_hi = [hi - m for hi, m in zip(his, means, strict=True)]

    ax.bar(labels, means, yerr=[yerr_lo, yerr_hi], capsize=6, alpha=0.8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0.0, max(1.0, max(his) * 1.05))
    ax.grid(True, axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    return out


def plot_judge_agreement_matrix(
    matrix: Sequence[Sequence[float]],
    *,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    save_path: Path | str,
    title: str = "Judge agreement (Cohen's kappa)",
) -> Path:
    """Heatmap of pairwise agreement values.

    Rows are typically judge configurations; columns are reference
    raters (humans, ensemble, etc.). Cell text shows the value to two
    decimals so a viewer doesn't need to read the colorbar precisely.
    """
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows else 0
    if any(len(row) != n_cols for row in matrix):
        raise ValueError("matrix rows must all have equal length")
    if len(row_labels) != n_rows or len(col_labels) != n_cols:
        raise ValueError("row_labels / col_labels must match matrix shape")

    fig, ax = plt.subplots(figsize=(max(4, n_cols), max(3, n_rows * 0.6)))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(n_cols))
    ax.set_yticks(range(n_rows))
    ax.set_xticklabels(col_labels, rotation=20, ha="right")
    ax.set_yticklabels(row_labels)
    ax.set_title(title)
    for i in range(n_rows):
        for j in range(n_cols):
            ax.text(
                j,
                i,
                f"{matrix[i][j]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, label="kappa")
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    return out
