"""Regression gate: compare two runs, classify, render PR comment.

The gate is the production-critical path that runs on every PR. Its
contract:

- Inputs: two ``list[Result]`` (baseline, candidate) covering the
  same models and example set.
- Output: a structured ``GateResult`` carrying a per-model verdict,
  a run-level aggregate verdict, the rendered PR comment input, and
  an exit code (0 = ok, 1 = block the merge).

Design choices:

- **Conservative aggregation.** Any model regressing makes the run
  regress. Better one false alarm than one silent regression.
- **Misconfiguration is a hard fail.** If the runs share zero models
  the gate exits 1 -- staying green on a bad CI config would mask
  real issues.
- **Continuous metrics are supported.** ``regression_diff`` returns
  per-model means; we run McNemar for binary metrics and a paired
  bootstrap otherwise. The PR comment renders whichever is present.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from evalforge.reporting.data import is_binary_metric, regression_diff
from evalforge.reporting.pr_comment import (
    PerModelDelta,
    PRCommentInput,
    Verdict,
    classify_verdict,
    per_model_delta_from,
    render_pr_comment,
)
from evalforge.runner.result import Result
from evalforge.stats.paired import (
    McNemarResult,
    PairedDiffResult,
    mcnemar_test,
    paired_bootstrap_diff,
)

ExitCode = Literal[0, 1]


class GateResult(BaseModel):
    """Outcome of running the gate on a (baseline, candidate) pair."""

    verdict: Verdict
    deltas: list[PerModelDelta]
    pr_comment_input: PRCommentInput
    rendered_comment: str
    exit_code: ExitCode

    model_config = ConfigDict(frozen=True)


def compute_gate(
    *,
    baseline: Sequence[Result],
    candidate: Sequence[Result],
    metric_name: str = "execution_accuracy",
    regression_threshold: float = -0.02,
    sig_alpha: float = 0.05,
    baseline_label: str,
    candidate_label: str,
    mlflow_run_url: str | None = None,
    candidate_artifact_url: str | None = None,
) -> GateResult:
    """Compute per-model deltas + aggregate verdict + rendered comment.

    Returns a ``GateResult``; CI scripts call this and ``sys.exit`` on
    ``result.exit_code``.

    Failure modes:

    - **Empty model intersection** → verdict ``unchanged`` but
      ``exit_code == 1``. The PR comment will say "no paired models
      found" so the on-call sees what's wrong.
    - **Single model regresses** → run verdict ``regressed``,
      ``exit_code == 1``.
    """
    deltas = regression_diff(baseline=baseline, candidate=candidate, metric_name=metric_name)
    is_binary = is_binary_metric(metric_name)

    per_model: list[PerModelDelta] = []
    for rd in deltas:
        a_scores, b_scores = _paired_scores(
            baseline=baseline,
            candidate=candidate,
            model_id=rd.model_id,
            metric_name=metric_name,
        )
        test = _run_paired_test(a_scores=a_scores, b_scores=b_scores, is_binary=is_binary)
        per_model.append(
            per_model_delta_from(
                rd,
                test,
                regression_threshold=regression_threshold,
                sig_alpha=sig_alpha,
            )
        )

    verdict = _aggregate_verdict(per_model)
    exit_code: ExitCode = 1 if (verdict == "regressed" or not per_model) else 0

    pr_input = PRCommentInput(
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        metric_name=metric_name,
        verdict=verdict,
        regression_threshold=regression_threshold,
        sig_alpha=sig_alpha,
        deltas=per_model,
        mlflow_run_url=mlflow_run_url,
        candidate_artifact_url=candidate_artifact_url,
    )
    rendered = render_pr_comment(pr_input)

    return GateResult(
        verdict=verdict,
        deltas=per_model,
        pr_comment_input=pr_input,
        rendered_comment=rendered,
        exit_code=exit_code,
    )


def _paired_scores(
    *,
    baseline: Sequence[Result],
    candidate: Sequence[Result],
    model_id: str,
    metric_name: str,
) -> tuple[list[float], list[float]]:
    """Return the baseline/candidate score vectors for ``model_id``,
    paired and ordered by ``example_id`` so the indices line up for
    the paired test."""
    b = {
        r.example_id: r.metric_scores[metric_name]
        for r in baseline
        if r.model_id == model_id and metric_name in r.metric_scores
    }
    c = {
        r.example_id: r.metric_scores[metric_name]
        for r in candidate
        if r.model_id == model_id and metric_name in r.metric_scores
    }
    ids = sorted(set(b) & set(c))
    return [b[i] for i in ids], [c[i] for i in ids]


def _run_paired_test(
    *,
    a_scores: list[float],
    b_scores: list[float],
    is_binary: bool,
) -> McNemarResult | PairedDiffResult | None:
    """Pick the right paired test for the metric type. Returns None
    when there's no data (the gate then renders a 'no paired models'
    comment)."""
    if not a_scores:
        return None
    if is_binary and all(s in (0.0, 1.0) for s in a_scores + b_scores):
        # Note the orientation: ``mcnemar_test(a, b)`` -- here
        # a=baseline, b=candidate, so n_a_correct_b_wrong is the
        # *newly-failed* count, matching what the PR comment surfaces.
        return mcnemar_test(a_scores, b_scores)
    return paired_bootstrap_diff(a_scores, b_scores)


def _aggregate_verdict(deltas: list[PerModelDelta]) -> Verdict:
    """Aggregate per-model verdicts into a run-level verdict.

    Rule: any model regressing -> regressed (conservative). Otherwise
    any model improving -> improved. Otherwise unchanged. We could
    return a more nuanced verdict (e.g. 'mixed') but CI gates need a
    binary "block or pass" decision and the per-model table already
    shows the nuance.
    """
    if not deltas:
        # Empty intersection: classify_verdict would say unchanged,
        # but the gate's exit code handles the 'fail loudly' case.
        return "unchanged"
    if any(d.model_verdict == "regressed" for d in deltas):
        return "regressed"
    if any(d.model_verdict == "improved" for d in deltas):
        return "improved"
    return "unchanged"


# Re-export so tests don't have to import from two places.
__all__ = ["GateResult", "classify_verdict", "compute_gate"]
