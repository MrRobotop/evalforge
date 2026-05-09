"""Tests for the PR comment formatter.

The formatter is pure markdown rendering: structured input -> string.
GitHub API glue lives elsewhere; here we exercise verdict classification,
threshold/alpha gating, and rendering of the canonical sections.
"""

from __future__ import annotations

import pytest

from evalforge.stats.paired import McNemarResult, PairedDiffResult


@pytest.mark.fast
def test_classify_regression_negative_delta_significant_below_threshold() -> None:
    from evalforge.reporting.pr_comment import classify_verdict

    # candidate is 5pp worse, p=0.001 -> regression
    v = classify_verdict(
        delta=-0.05,
        p_value=0.001,
        regression_threshold=-0.02,
        sig_alpha=0.05,
    )
    assert v == "regressed"


@pytest.mark.fast
def test_classify_regression_negative_but_within_threshold_is_unchanged() -> None:
    from evalforge.reporting.pr_comment import classify_verdict

    # 1pp drop, threshold is 2pp -> noise, not a regression
    v = classify_verdict(
        delta=-0.01,
        p_value=0.001,
        regression_threshold=-0.02,
        sig_alpha=0.05,
    )
    assert v == "unchanged"


@pytest.mark.fast
def test_classify_regression_negative_below_threshold_but_not_significant() -> None:
    from evalforge.reporting.pr_comment import classify_verdict

    # 5pp drop but p=0.5 -> not significant -> unchanged (could be small-n)
    v = classify_verdict(
        delta=-0.05,
        p_value=0.5,
        regression_threshold=-0.02,
        sig_alpha=0.05,
    )
    assert v == "unchanged"


@pytest.mark.fast
def test_classify_regression_positive_delta_significant_is_improved() -> None:
    from evalforge.reporting.pr_comment import classify_verdict

    v = classify_verdict(
        delta=0.04,
        p_value=0.001,
        regression_threshold=-0.02,
        sig_alpha=0.05,
    )
    assert v == "improved"


@pytest.mark.fast
def test_classify_regression_no_p_value_falls_back_to_threshold_only() -> None:
    """Continuous metrics may not have a p-value (only a CI). The
    classifier should still produce a verdict based on the threshold."""
    from evalforge.reporting.pr_comment import classify_verdict

    # No p_value, but delta below threshold and CI excludes 0 -> regression
    v = classify_verdict(
        delta=-0.05,
        p_value=None,
        regression_threshold=-0.02,
        sig_alpha=0.05,
        ci_lo=-0.08,
        ci_hi=-0.02,
    )
    assert v == "regressed"

    # CI includes 0 -> not significant -> unchanged
    v2 = classify_verdict(
        delta=-0.05,
        p_value=None,
        regression_threshold=-0.02,
        sig_alpha=0.05,
        ci_lo=-0.10,
        ci_hi=0.01,
    )
    assert v2 == "unchanged"


@pytest.mark.fast
def test_per_model_delta_from_mcnemar_round_trips() -> None:
    """Helper that bridges (RegressionDelta, McNemarResult) -> PerModelDelta."""
    from evalforge.reporting.data import RegressionDelta
    from evalforge.reporting.pr_comment import per_model_delta_from

    rd = RegressionDelta(
        model_id="gpt-4o-mini",
        metric_name="execution_accuracy",
        n_paired=50,
        baseline_mean=0.80,
        candidate_mean=0.74,
        delta=-0.06,
        newly_failed_examples=["e1", "e2", "e3"],
        newly_passed_examples=[],
    )
    test = McNemarResult(
        n_a_correct_b_wrong=3,  # baseline-only correct
        n_a_wrong_b_correct=0,
        statistic=0.0,
        p_value=0.25,
    )
    p = per_model_delta_from(rd, test)
    assert p.model_id == "gpt-4o-mini"
    assert p.baseline_mean == 0.80
    assert p.candidate_mean == 0.74
    assert p.delta == pytest.approx(-0.06)
    assert p.p_value == pytest.approx(0.25)
    assert p.n_newly_failed == 3
    assert p.n_newly_passed == 0
    assert p.test_method == "mcnemar_exact"


@pytest.mark.fast
def test_per_model_delta_from_paired_bootstrap() -> None:
    from evalforge.reporting.data import RegressionDelta
    from evalforge.reporting.pr_comment import per_model_delta_from

    rd = RegressionDelta(
        model_id="claude-haiku",
        metric_name="component_f1",
        n_paired=50,
        baseline_mean=0.71,
        candidate_mean=0.73,
        delta=0.02,
        newly_failed_examples=[],
        newly_passed_examples=[],
    )
    test = PairedDiffResult(mean_diff=0.02, lo=-0.01, hi=0.05, n=50)
    p = per_model_delta_from(rd, test)
    assert p.p_value is None  # bootstrap returns CI, not p
    assert p.ci_lo == pytest.approx(-0.01)
    assert p.ci_hi == pytest.approx(0.05)
    assert p.test_method == "paired_bootstrap"


@pytest.mark.fast
def test_render_pr_comment_regression_verdict() -> None:
    from evalforge.reporting.pr_comment import (
        PerModelDelta,
        PRCommentInput,
        render_pr_comment,
    )

    inp = PRCommentInput(
        baseline_label="main@abc123",
        candidate_label="PR #42 (def456)",
        metric_name="execution_accuracy",
        verdict="regressed",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        deltas=[
            PerModelDelta(
                model_id="gpt-4o-mini",
                n_paired=100,
                baseline_mean=0.80,
                candidate_mean=0.74,
                delta=-0.06,
                p_value=0.001,
                ci_lo=None,
                ci_hi=None,
                n_newly_failed=8,
                n_newly_passed=2,
                test_method="mcnemar_exact",
                model_verdict="regressed",
            ),
        ],
        mlflow_run_url=None,
    )
    md = render_pr_comment(inp)
    # Marker that lets us upsert the same comment idempotently.
    assert "<!-- evalforge-pr-comment -->" in md
    # Verdict header is unmistakable.
    assert "Regression detected" in md or "REGRESSION" in md.upper()
    # Per-model row visible.
    assert "gpt-4o-mini" in md
    assert "0.80" in md
    assert "0.74" in md
    # Sign of delta visible (negative).
    assert "-0.06" in md or "-6.00pp" in md or "-6 pp" in md
    # p-value rendered.
    assert "0.001" in md
    # Threshold and alpha disclosed in the footer (transparency).
    assert "-0.02" in md or "2 pp" in md or "2pp" in md
    assert "0.05" in md


@pytest.mark.fast
def test_render_pr_comment_improved_verdict() -> None:
    from evalforge.reporting.pr_comment import (
        PerModelDelta,
        PRCommentInput,
        render_pr_comment,
    )

    inp = PRCommentInput(
        baseline_label="main",
        candidate_label="PR",
        metric_name="execution_accuracy",
        verdict="improved",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        deltas=[
            PerModelDelta(
                model_id="m1",
                n_paired=50,
                baseline_mean=0.70,
                candidate_mean=0.78,
                delta=0.08,
                p_value=0.002,
                ci_lo=None,
                ci_hi=None,
                n_newly_failed=1,
                n_newly_passed=5,
                test_method="mcnemar_exact",
                model_verdict="improved",
            ),
        ],
    )
    md = render_pr_comment(inp)
    assert "Improved" in md or "IMPROVED" in md.upper()
    # No regression alarm in the headline.
    assert "Regression" not in md or "No regression" in md


@pytest.mark.fast
def test_render_pr_comment_unchanged_verdict() -> None:
    from evalforge.reporting.pr_comment import (
        PerModelDelta,
        PRCommentInput,
        render_pr_comment,
    )

    inp = PRCommentInput(
        baseline_label="main",
        candidate_label="PR",
        metric_name="execution_accuracy",
        verdict="unchanged",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        deltas=[
            PerModelDelta(
                model_id="m1",
                n_paired=50,
                baseline_mean=0.70,
                candidate_mean=0.71,
                delta=0.01,
                p_value=0.50,
                ci_lo=None,
                ci_hi=None,
                n_newly_failed=2,
                n_newly_passed=2,
                test_method="mcnemar_exact",
                model_verdict="unchanged",
            ),
        ],
    )
    md = render_pr_comment(inp)
    assert ("No regression" in md) or ("Unchanged" in md) or ("UNCHANGED" in md.upper())


@pytest.mark.fast
def test_render_pr_comment_includes_run_links_when_provided() -> None:
    from evalforge.reporting.pr_comment import (
        PerModelDelta,
        PRCommentInput,
        render_pr_comment,
    )

    inp = PRCommentInput(
        baseline_label="main@abc",
        candidate_label="PR @def",
        metric_name="execution_accuracy",
        verdict="unchanged",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        deltas=[
            PerModelDelta(
                model_id="m1",
                n_paired=50,
                baseline_mean=0.70,
                candidate_mean=0.70,
                delta=0.0,
                p_value=1.0,
                ci_lo=None,
                ci_hi=None,
                n_newly_failed=0,
                n_newly_passed=0,
                test_method="mcnemar_exact",
                model_verdict="unchanged",
            ),
        ],
        mlflow_run_url="http://localhost:5000/#/experiments/1/runs/abc",
        candidate_artifact_url="https://github.com/x/y/actions/runs/123",
    )
    md = render_pr_comment(inp)
    assert "http://localhost:5000/#/experiments/1/runs/abc" in md
    assert "https://github.com/x/y/actions/runs/123" in md


@pytest.mark.fast
def test_render_pr_comment_renders_movers_section_only_when_non_empty() -> None:
    """If the run produced no newly-failed and no newly-passed examples
    across all models, suppress the movers heading -- a noisy header
    with empty content is bad UX."""
    from evalforge.reporting.pr_comment import (
        PerModelDelta,
        PRCommentInput,
        render_pr_comment,
    )

    inp = PRCommentInput(
        baseline_label="main",
        candidate_label="PR",
        metric_name="execution_accuracy",
        verdict="unchanged",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        deltas=[
            PerModelDelta(
                model_id="m1",
                n_paired=50,
                baseline_mean=0.70,
                candidate_mean=0.70,
                delta=0.0,
                p_value=1.0,
                ci_lo=None,
                ci_hi=None,
                n_newly_failed=0,
                n_newly_passed=0,
                test_method="mcnemar_exact",
                model_verdict="unchanged",
            ),
        ],
    )
    md = render_pr_comment(inp)
    assert "Movers" not in md  # empty -> hidden


@pytest.mark.fast
def test_render_pr_comment_empty_deltas_renders_warning() -> None:
    """If no models could be paired, the comment must say so loudly --
    silently rendering a comment with no rows would mask CI bugs."""
    from evalforge.reporting.pr_comment import PRCommentInput, render_pr_comment

    inp = PRCommentInput(
        baseline_label="main",
        candidate_label="PR",
        metric_name="execution_accuracy",
        verdict="unchanged",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        deltas=[],
    )
    md = render_pr_comment(inp)
    assert "no paired models" in md.lower() or "no models" in md.lower()
