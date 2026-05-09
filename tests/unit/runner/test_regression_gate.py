"""Tests for the regression-gate compute helper.

The gate is the production-critical path: misclassifying a regression
as 'unchanged' silently lets bad code through CI. The tests exercise
the same threshold/alpha boundaries used in production -- if a
contributor changes the defaults later, these will flag the impact.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from evalforge.runner.result import Result


def _r(model_id: str, example_id: str, score: float) -> Result:
    """Construct a minimal Result with just enough fields for the gate.

    The gate only reads ``model_id``, ``example_id``, and
    ``metric_scores``; the rest is required by the schema but
    semantically irrelevant here."""
    return Result(
        example_id=example_id,
        dataset_name="spider",
        db_id="x",
        model_id=model_id,
        prompt_version="v0",
        question="",
        gold_sql="",
        raw_response="",
        predicted_sql="",
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        latency_ms=0.0,
        cached=False,
        metric_scores={"execution_accuracy": score},
    )


def _baseline_correct_at(rate: float, n: int = 100) -> Sequence[Result]:
    return [_r("m", f"e{i}", 1.0 if i < round(rate * n) else 0.0) for i in range(n)]


def _candidate_correct_at(rate: float, n: int = 100) -> Sequence[Result]:
    """Build a candidate where the wrong examples are *the same set* as the
    baseline's wrong examples up to the overlap, so the paired test sees
    the maximum possible signal."""
    return [_r("m", f"e{i}", 1.0 if i < round(rate * n) else 0.0) for i in range(n)]


@pytest.mark.fast
def test_compute_gate_unchanged_when_runs_are_identical() -> None:
    from evalforge.runner.regression_gate import compute_gate

    base = _baseline_correct_at(0.80)
    cand = _candidate_correct_at(0.80)
    result = compute_gate(
        baseline=base,
        candidate=cand,
        metric_name="execution_accuracy",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        baseline_label="main",
        candidate_label="pr",
    )
    assert result.verdict == "unchanged"
    assert len(result.deltas) == 1
    assert result.deltas[0].delta == 0.0


@pytest.mark.fast
def test_compute_gate_regression_with_significant_drop() -> None:
    """Baseline 95/100 vs candidate 80/100, where every candidate
    failure is also a baseline pass -- maximally significant."""
    from evalforge.runner.regression_gate import compute_gate

    n = 100
    # baseline: first 95 correct
    base = [_r("m", f"e{i}", 1.0 if i < 95 else 0.0) for i in range(n)]
    # candidate: first 80 correct (broke the next 15 that baseline got right)
    cand = [_r("m", f"e{i}", 1.0 if i < 80 else 0.0) for i in range(n)]
    result = compute_gate(
        baseline=base,
        candidate=cand,
        metric_name="execution_accuracy",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        baseline_label="main",
        candidate_label="pr",
    )
    assert result.verdict == "regressed"
    # newly-failed = 15 (baseline-correct, candidate-wrong)
    assert result.deltas[0].n_newly_failed == 15
    # exit_code is 1 (CI gate fails)
    assert result.exit_code == 1


@pytest.mark.fast
def test_compute_gate_improvement_does_not_fail_ci() -> None:
    from evalforge.runner.regression_gate import compute_gate

    n = 100
    base = [_r("m", f"e{i}", 1.0 if i < 70 else 0.0) for i in range(n)]
    cand = [_r("m", f"e{i}", 1.0 if i < 90 else 0.0) for i in range(n)]
    result = compute_gate(
        baseline=base,
        candidate=cand,
        metric_name="execution_accuracy",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        baseline_label="main",
        candidate_label="pr",
    )
    assert result.verdict == "improved"
    assert result.exit_code == 0


@pytest.mark.fast
def test_compute_gate_aggregates_conservatively_one_bad_model_fails_run() -> None:
    """Two models: A is unchanged, B regresses. Aggregate must be
    'regressed' -- any regression fails the gate. (False negatives
    are worse than false positives in CI.)"""
    from evalforge.runner.regression_gate import compute_gate

    n = 100
    # Model A: identical (unchanged)
    a_base = [_r("a", f"e{i}", 1.0 if i < 80 else 0.0) for i in range(n)]
    a_cand = [_r("a", f"e{i}", 1.0 if i < 80 else 0.0) for i in range(n)]
    # Model B: 95 -> 75 (regression)
    b_base = [_r("b", f"e{i}", 1.0 if i < 95 else 0.0) for i in range(n)]
    b_cand = [_r("b", f"e{i}", 1.0 if i < 75 else 0.0) for i in range(n)]

    result = compute_gate(
        baseline=list(a_base) + list(b_base),
        candidate=list(a_cand) + list(b_cand),
        metric_name="execution_accuracy",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        baseline_label="main",
        candidate_label="pr",
    )
    assert result.verdict == "regressed"
    assert result.exit_code == 1
    # Both models present in deltas
    ids = {d.model_id for d in result.deltas}
    assert ids == {"a", "b"}


@pytest.mark.fast
def test_compute_gate_skips_models_only_in_one_run() -> None:
    """Models present only in baseline or only in candidate are skipped
    silently; the gate's PR comment will mention this in the metadata."""
    from evalforge.runner.regression_gate import compute_gate

    base = _baseline_correct_at(0.80)
    cand_other_model = [_r("different", f"e{i}", 1.0 if i < 80 else 0.0) for i in range(100)]
    result = compute_gate(
        baseline=base,
        candidate=cand_other_model,
        metric_name="execution_accuracy",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        baseline_label="main",
        candidate_label="pr",
    )
    # No paired models -> verdict defaults to unchanged but exit nonzero
    # so CI can fail loudly on a misconfigured comparison.
    assert result.deltas == []
    assert result.verdict == "unchanged"
    assert result.exit_code == 1  # misconfiguration -> fail loudly


@pytest.mark.fast
def test_compute_gate_propagates_pr_comment_metadata() -> None:
    """Run-level metadata (labels, MLflow URL, artifact URL) must end
    up on the PRCommentInput so the rendered comment is informative."""
    from evalforge.runner.regression_gate import compute_gate

    base = _baseline_correct_at(0.80)
    cand = _candidate_correct_at(0.80)
    result = compute_gate(
        baseline=base,
        candidate=cand,
        metric_name="execution_accuracy",
        regression_threshold=-0.02,
        sig_alpha=0.05,
        baseline_label="main@abc123",
        candidate_label="PR @def456",
        mlflow_run_url="http://mlflow.local/runs/xyz",
        candidate_artifact_url="https://github.com/x/y/actions/runs/1",
    )
    assert result.pr_comment_input.baseline_label == "main@abc123"
    assert result.pr_comment_input.candidate_label == "PR @def456"
    assert result.pr_comment_input.mlflow_run_url == "http://mlflow.local/runs/xyz"
    assert result.pr_comment_input.candidate_artifact_url == "https://github.com/x/y/actions/runs/1"
