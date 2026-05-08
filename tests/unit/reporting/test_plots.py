"""Tests for the SVG plot helpers.

We don't pixel-compare; we verify each helper writes a valid SVG file
that contains the expected structural markers (e.g. ``<svg`` root tag,
required elements like text labels). Going deeper would couple tests
to matplotlib's internal rendering, which churns across versions.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from evalforge.reporting.plots import (
    plot_judge_agreement_matrix,
    plot_metric_with_ci,
    plot_pareto,
)


def _is_svg(path: Path) -> bool:
    text = path.read_text()
    return text.lstrip().startswith("<?xml") and "<svg" in text


@pytest.mark.fast
def test_plot_pareto_writes_svg(tmp_path: Path) -> None:
    points = [
        {"model_id": "cheap", "cost_usd": 0.01, "execution_accuracy": 0.6},
        {"model_id": "mid", "cost_usd": 0.10, "execution_accuracy": 0.75},
        {"model_id": "expensive", "cost_usd": 1.00, "execution_accuracy": 0.85},
        {"model_id": "dominated", "cost_usd": 0.20, "execution_accuracy": 0.65},
    ]
    out = plot_pareto(points, save_path=tmp_path / "pareto.svg")
    assert out.exists()
    assert _is_svg(out)
    body = out.read_text()
    assert "cheap" in body  # labels present
    assert "expensive" in body
    # Frontier label only renders when ≥2 frontier points exist.
    assert "Pareto frontier" in body


@pytest.mark.fast
def test_plot_pareto_with_single_point_does_not_crash(tmp_path: Path) -> None:
    points = [
        {"model_id": "solo", "cost_usd": 0.1, "execution_accuracy": 0.7},
    ]
    out = plot_pareto(points, save_path=tmp_path / "solo.svg")
    assert out.exists() and _is_svg(out)
    # Frontier line is suppressed when there's only one point.
    assert "Pareto frontier" not in out.read_text()


@pytest.mark.fast
def test_plot_metric_with_ci_writes_svg(tmp_path: Path) -> None:
    rows = [
        {"model_id": "m1", "mean": 0.6, "lo": 0.55, "hi": 0.65},
        {"model_id": "m2", "mean": 0.7, "lo": 0.65, "hi": 0.75},
        {"model_id": "m3", "mean": 0.45, "lo": 0.4, "hi": 0.5},
    ]
    out = plot_metric_with_ci(rows, save_path=tmp_path / "ci.svg", title="EA with 95% CI")
    assert out.exists() and _is_svg(out)
    body = out.read_text()
    # All model labels render.
    for label in ("m1", "m2", "m3"):
        assert label in body
    assert "EA with 95% CI" in body


@pytest.mark.fast
def test_plot_judge_agreement_matrix_writes_svg(tmp_path: Path) -> None:
    matrix = [
        [1.00, 0.85, 0.72],
        [0.85, 1.00, 0.78],
        [0.72, 0.78, 1.00],
    ]
    out = plot_judge_agreement_matrix(
        matrix,
        row_labels=["judge_a", "judge_b", "judge_c"],
        col_labels=["judge_a", "judge_b", "judge_c"],
        save_path=tmp_path / "agreement.svg",
    )
    assert out.exists() and _is_svg(out)
    body = out.read_text()
    # Cell-text annotations render the values.
    assert "0.85" in body
    assert "0.72" in body


@pytest.mark.fast
def test_plot_judge_agreement_matrix_shape_mismatch_raises(tmp_path: Path) -> None:
    matrix = [[1.0, 0.5], [0.5, 1.0]]
    with pytest.raises(ValueError, match="match matrix shape"):
        plot_judge_agreement_matrix(
            matrix,
            row_labels=["a", "b"],
            col_labels=["a"],  # wrong
            save_path=tmp_path / "x.svg",
        )


@pytest.mark.fast
def test_plot_judge_agreement_matrix_jagged_rows_raise(tmp_path: Path) -> None:
    matrix = [[1.0, 0.5], [0.5]]  # second row shorter
    with pytest.raises(ValueError, match="equal length"):
        plot_judge_agreement_matrix(
            matrix,
            row_labels=["a", "b"],
            col_labels=["a", "b"],
            save_path=tmp_path / "x.svg",
        )


@pytest.mark.fast
def test_plot_helpers_create_parent_directories(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "nested" / "out.svg"
    points = [{"model_id": "x", "cost_usd": 0.1, "execution_accuracy": 0.5}]
    plot_pareto(points, save_path=nested)
    assert nested.exists()
