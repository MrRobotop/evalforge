"""Render a regression-aware PR comment as Markdown.

This module is *pure*: structured input -> markdown string. The
GitHub API glue (idempotent upsert via the ``gh`` CLI) lives in
``evalforge.reporting.github`` so we can preview comments locally
without authentication.

Why a marker comment in the rendered output? CI runs the eval on
every push; we want one comment that updates in place, not a wall
of historical comments. The ``<!-- evalforge-pr-comment -->`` marker
is what the upsert glue searches for.

Verdict classification rules (see ``classify_verdict``):

- ``regressed``  : delta below ``regression_threshold`` AND the
                   paired test rejects "no change" at ``sig_alpha``.
                   (The threshold guards against noise; the alpha
                   guards against small-n flips.)
- ``improved``   : delta strictly positive AND significant.
- ``unchanged``  : everything else.

Continuous metrics (paired-bootstrap) report a CI rather than a
p-value. We treat "CI excludes 0" as the significance proxy.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from evalforge.reporting.data import RegressionDelta
from evalforge.stats.paired import McNemarResult, PairedDiffResult

Verdict = Literal["regressed", "improved", "unchanged"]

PR_COMMENT_MARKER = "<!-- evalforge-pr-comment -->"


class PerModelDelta(BaseModel):
    """One model's row in the PR comment.

    Wraps a ``RegressionDelta`` with the paired test's outcome and a
    per-model verdict (so the renderer can flag specific rows even
    when the run-level verdict is "unchanged" -- one bad model in a
    multi-model run shouldn't get masked by an aggregate "unchanged").
    """

    model_id: str
    n_paired: int
    baseline_mean: float
    candidate_mean: float
    delta: float
    # Exactly one of (p_value) or (ci_lo, ci_hi) is populated, depending
    # on whether the metric is binary (McNemar) or continuous (bootstrap).
    p_value: float | None
    ci_lo: float | None
    ci_hi: float | None
    n_newly_failed: int
    n_newly_passed: int
    test_method: str
    model_verdict: Verdict

    model_config = ConfigDict(frozen=True)


class PRCommentInput(BaseModel):
    """Structured input for ``render_pr_comment``.

    Two label fields (baseline / candidate) instead of bare run IDs:
    CI usually has more useful labels (commit SHAs, PR titles) and
    raw MLflow run IDs are not human-friendly.
    """

    baseline_label: str
    candidate_label: str
    metric_name: str
    verdict: Verdict
    regression_threshold: float  # negative: e.g. -0.02 = 2 pp drop
    sig_alpha: float
    deltas: list[PerModelDelta]
    mlflow_run_url: str | None = None
    candidate_artifact_url: str | None = None

    model_config = ConfigDict(frozen=True)


def classify_verdict(
    *,
    delta: float,
    p_value: float | None,
    regression_threshold: float,
    sig_alpha: float,
    ci_lo: float | None = None,
    ci_hi: float | None = None,
) -> Verdict:
    """Decide the verdict from a delta and a significance signal.

    A negative delta is a regression iff:
      1. it is more negative than ``regression_threshold`` (noise gate), and
      2. the paired test is significant at ``sig_alpha`` (statistical gate).

    For continuous metrics where ``p_value`` is None, fall back to
    "CI excludes 0" as the significance proxy.
    """
    if p_value is not None:
        significant = p_value < sig_alpha
    elif ci_lo is not None and ci_hi is not None:
        significant = ci_lo > 0 or ci_hi < 0
    else:
        # No significance signal at all: be conservative -- call it unchanged.
        significant = False

    if not significant:
        return "unchanged"
    if delta <= regression_threshold:
        return "regressed"
    if delta > 0:
        return "improved"
    return "unchanged"


def per_model_delta_from(
    rd: RegressionDelta,
    test: McNemarResult | PairedDiffResult | None,
    *,
    regression_threshold: float = -0.02,
    sig_alpha: float = 0.05,
) -> PerModelDelta:
    """Bridge from the dashboard's ``RegressionDelta`` + paired test
    output to the PR-comment row type.

    The classifier runs here so the renderer stays purely presentational.
    """
    p_value: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    test_method = "none"

    if isinstance(test, McNemarResult):
        p_value = test.p_value
        test_method = test.method
    elif isinstance(test, PairedDiffResult):
        ci_lo = test.lo
        ci_hi = test.hi
        test_method = test.method

    model_verdict = classify_verdict(
        delta=rd.delta,
        p_value=p_value,
        regression_threshold=regression_threshold,
        sig_alpha=sig_alpha,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
    )

    return PerModelDelta(
        model_id=rd.model_id,
        n_paired=rd.n_paired,
        baseline_mean=rd.baseline_mean,
        candidate_mean=rd.candidate_mean,
        delta=rd.delta,
        p_value=p_value,
        ci_lo=ci_lo,
        ci_hi=ci_hi,
        n_newly_failed=len(rd.newly_failed_examples),
        n_newly_passed=len(rd.newly_passed_examples),
        test_method=test_method,
        model_verdict=model_verdict,
    )


_HEADLINE = {
    "regressed": "Regression detected",
    "improved": "Improved",
    "unchanged": "No regression detected",
}

_HEADLINE_ICON = {
    "regressed": "[REGRESSION]",
    "improved": "[IMPROVED]",
    "unchanged": "[OK]",
}


def render_pr_comment(inp: PRCommentInput) -> str:
    """Return the PR comment as a Markdown string.

    The comment opens with an HTML marker so the upsert glue can find
    and replace this same comment on subsequent CI runs (idempotent).
    """
    lines: list[str] = []
    lines.append(PR_COMMENT_MARKER)
    lines.append(
        f"## {_HEADLINE_ICON[inp.verdict]} {_HEADLINE[inp.verdict]} -- `{inp.metric_name}`"
    )
    lines.append("")
    lines.append(f"**Baseline:** `{inp.baseline_label}`  ")
    lines.append(f"**Candidate:** `{inp.candidate_label}`")
    lines.append("")

    if not inp.deltas:
        lines.append(
            "> **No paired models found between baseline and candidate.** "
            "This usually means the runs evaluated different model lists "
            "or different example sets. Check the CI logs."
        )
        lines.append("")
        lines.append(_render_footer(inp))
        return "\n".join(lines)

    lines.extend(_render_per_model_table(inp))
    lines.append("")

    movers = _render_movers_section(inp)
    if movers:
        lines.extend(movers)
        lines.append("")

    lines.append(_render_footer(inp))
    return "\n".join(lines)


def _render_per_model_table(inp: PRCommentInput) -> list[str]:
    """Per-model row table.

    Columns chosen for at-a-glance reading: name, sample size, baseline,
    candidate, signed delta in pp, significance signal, and a verdict
    pill. Sample size sits next to the means so reviewers see when the
    n is too small for the delta to mean anything.
    """
    out = ["| Model | n | Baseline | Candidate | Delta | Signif. | Verdict |"]
    out.append("|---|---:|---:|---:|---:|---|---|")
    for d in inp.deltas:
        signif = _format_signif(d)
        verdict_pill = _verdict_pill(d.model_verdict)
        delta_pp = d.delta * 100.0
        # Show both the raw delta (matches what's logged in MLflow) and
        # the percentage-point form (easier to skim in PR review).
        delta_str = f"{d.delta:+.3f} ({delta_pp:+.2f} pp)"
        out.append(
            f"| `{d.model_id}` "
            f"| {d.n_paired} "
            f"| {d.baseline_mean:.3f} "
            f"| {d.candidate_mean:.3f} "
            f"| {delta_str} "
            f"| {signif} "
            f"| {verdict_pill} |"
        )
    return out


def _format_signif(d: PerModelDelta) -> str:
    """Render the significance cell -- p-value for binary metrics
    (McNemar), CI for continuous metrics (paired bootstrap).

    Tiny p-values are shown as ``< 1e-3`` rather than ``0.000``: a
    rendered zero is a methodological smell (p-values are never
    exactly zero from finite-sample tests)."""
    if d.p_value is not None:
        if d.p_value < 1e-3:
            return "p < 1e-3"
        return f"p = {d.p_value:.3f}"
    if d.ci_lo is not None and d.ci_hi is not None:
        return f"95% CI [{d.ci_lo:+.3f}, {d.ci_hi:+.3f}]"
    return "n/a"


def _verdict_pill(v: Verdict) -> str:
    return {
        "regressed": "**REGRESSED**",
        "improved": "**improved**",
        "unchanged": "unchanged",
    }[v]


def _render_movers_section(inp: PRCommentInput) -> list[str]:
    """Section listing which models broke or fixed examples.

    Suppressed entirely when no model has any movers -- empty headers
    are noise. We show counts only (not example IDs) to keep the
    comment compact; reviewers can drill into MLflow / the dashboard
    for the example list."""
    rows: list[tuple[str, int, int]] = [
        (d.model_id, d.n_newly_failed, d.n_newly_passed)
        for d in inp.deltas
        if d.n_newly_failed or d.n_newly_passed
    ]
    if not rows:
        return []

    out = ["### Movers"]
    out.append("")
    out.append("| Model | Newly failed | Newly passed |")
    out.append("|---|---:|---:|")
    for model_id, newly_failed, newly_passed in rows:
        out.append(f"| `{model_id}` | {newly_failed} | {newly_passed} |")
    return out


def _render_footer(inp: PRCommentInput) -> str:
    """Footer disclosing the gates we used + run-context links.

    The threshold/alpha disclosure is methodological hygiene -- a
    reviewer reading the comment should not have to dig into CI YAML
    to know what 'regression' means here.
    """
    threshold_pp = abs(inp.regression_threshold) * 100.0
    parts = [
        "<details><summary>About this check</summary>",
        "",
        (
            f"- **Drop threshold**: > {threshold_pp:.1f} pp drop counts as a "
            f"regression (`{inp.regression_threshold:+.3f}`)"
        ),
        f"- **Significance alpha**: {inp.sig_alpha} (paired test)",
        (
            "- Binary metrics use the exact-binomial McNemar test; "
            "continuous metrics use a paired bootstrap (95% CI)."
        ),
    ]
    if inp.mlflow_run_url:
        parts.append(f"- [MLflow run]({inp.mlflow_run_url})")
    if inp.candidate_artifact_url:
        parts.append(f"- [CI artifacts]({inp.candidate_artifact_url})")
    parts.append("")
    parts.append("</details>")
    return "\n".join(parts)
