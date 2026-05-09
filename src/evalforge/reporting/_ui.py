"""Shared dashboard formatting + small UI helpers.

Pulled out of the page modules so consistency across pages is
enforced by a single source. Pure functions; no Streamlit
dependency at import time so they're trivial to unit-test.

Conventions:

- **Accuracy / proportion / kappa**: 3 decimals, no leading zero
  trim. ``0.612`` reads better than ``0.6118`` for at-a-glance
  comparison.
- **CI bounds**: same as the underlying mean (3 decimals) — same
  precision so they line up vertically in tables.
- **Cost (USD)**: dollar sign, 4 decimals when < 1, 2 decimals
  when >= 1. ``$0.0023`` and ``$12.41`` both read naturally.
- **Latency (ms)**: 1 decimal. ``234.5 ms`` is the right resolution
  for human-scale latencies.
- **Counts (n)**: integer, no decimals.
- **Deltas**: signed, 3 decimals, with a leading sign so
  ``-0.042`` and ``+0.042`` line up cleanly.
"""

from __future__ import annotations

from typing import Literal


def fmt_accuracy(x: float) -> str:
    """Render an accuracy/proportion/kappa-style number."""
    return f"{x:.3f}"


def fmt_cost_usd(x: float | None) -> str:
    """Render a USD cost. ``None`` → ``"n/a"`` (pricing missing)."""
    if x is None:
        return "n/a"
    if x < 1.0:
        return f"${x:.4f}"
    return f"${x:.2f}"


def fmt_latency_ms(x: float) -> str:
    """Render a latency in ms with one decimal."""
    return f"{x:.1f} ms"


def fmt_int(n: int) -> str:
    return f"{n:,}"


def fmt_delta(x: float) -> str:
    """Render a signed delta with leading sign."""
    return f"{x:+.3f}"


def fmt_p_value(p: float) -> str:
    """Render a p-value. Below 0.001 collapses to '<0.001' (signal-bias)."""
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo:.3f}, {hi:.3f}]"


def kappa_band(kappa: float) -> Literal["poor", "moderate", "strong", "very_strong"]:
    """Human-readable bucket for Cohen's kappa.

    Bins follow the conventional Landis & Koch labels but are wider so
    they correspond to actionable decisions:

    - kappa < 0.4: poor — not a trustworthy judge.
    - 0.4 <= kappa < 0.6: moderate — usable for triage, not headlines.
    - 0.6 <= kappa < 0.8: strong — usable for headline reporting.
    - kappa >= 0.8: very_strong — judge agrees with humans nearly always.
    """
    import math

    if math.isnan(kappa):
        return "poor"
    if kappa < 0.4:
        return "poor"
    if kappa < 0.6:
        return "moderate"
    if kappa < 0.8:
        return "strong"
    return "very_strong"


# Color is hex so it works in light + dark Streamlit themes.
_KAPPA_COLOR: dict[str, str] = {
    "poor": "#d62728",  # red
    "moderate": "#ff7f0e",  # orange
    "strong": "#2ca02c",  # green
    "very_strong": "#1f77b4",  # blue
}


def kappa_color(kappa: float) -> str:
    return _KAPPA_COLOR[kappa_band(kappa)]


def delta_color(delta: float) -> str:
    """Green for improvement, red for regression, gray for tiny deltas.

    The 0.005 threshold is "below this isn't worth highlighting" — a
    delta that small almost certainly sits inside the CI's noise.
    """
    if delta > 0.005:
        return "#2ca02c"  # green
    if delta < -0.005:
        return "#d62728"  # red
    return "#7f7f7f"  # gray


# Glossary entries surfaced via expanders on each page. Keeping the
# text in one place means the dashboard's vocabulary stays consistent
# and a single edit propagates everywhere.
GLOSSARY: dict[str, str] = {
    "execution_accuracy": (
        "Execution Accuracy (EA) — the predicted SQL is correct iff its "
        "result set is equivalent to the gold SQL's. Equivalence is "
        "multiset-based unless the gold has a top-level ORDER BY. "
        "Headline metric for text-to-SQL."
    ),
    "exact_set_match": (
        "Exact Set Match (ESM) — Spider's original syntactic metric. "
        "Equal after lowercasing, whitespace collapse, AS-alias strip, "
        "and SELECT-projection sort. A floor on EA: anything that scores "
        "ESM=1 also scores EA=1 (modulo column-name strictness)."
    ),
    "component_match": (
        "Component Matching — mean per-clause F1 (SELECT, WHERE, GROUP "
        "BY, HAVING, ORDER BY). Diagnostic, not a summary number — use "
        "it to surface *which* clause type a model fumbles."
    ),
    "pass_rate": (
        "Pass Rate — for code generation (HumanEval). The candidate "
        "function passes iff the benchmark's check() runs to completion "
        "without raising. Each candidate runs in a fresh subprocess with "
        "a wall-clock timeout (no in-process exec). Binary metric: "
        "small-n CIs use Wilson, paired comparisons use McNemar."
    ),
    "wilson_score": (
        "Wilson score interval — preferred CI for binomial proportions "
        "when n is small (~< 30). Better-calibrated coverage than the "
        "percentile bootstrap in that regime."
    ),
    "percentile_bootstrap": (
        "Percentile bootstrap — resamples observations with replacement "
        "10000 times; the 2.5th and 97.5th percentiles of the bootstrap "
        "means form the 95% CI. Works for any sample mean."
    ),
    "mcnemar": (
        "McNemar's test — paired comparison for binary outcomes on the "
        "same example set. Looks only at *discordant* pairs (one model "
        "right, the other wrong); concordant pairs cancel out. Far more "
        "powerful than independent-proportions when the data is paired."
    ),
    "paired_bootstrap": (
        "Paired bootstrap — resamples the (a_i, b_i) pairs together so "
        "the paired structure is preserved. Reports mean delta and a "
        "95% CI on the delta. CI excluding zero is the standard "
        "significance proxy."
    ),
    "kappa": (
        "Cohen's kappa - agreement corrected for chance. >=0.8 strong, "
        "0.6 to 0.8 moderate-to-strong, <0.6 don't trust as a headline. "
        "Abstaining judges are excluded from kappa rather than counted "
        "as wrong."
    ),
    "pareto_frontier": (
        "Pareto frontier — the set of models dominated by no other on "
        "(cost, accuracy). A model is dominated iff another is at "
        "least as cheap AND at least as accurate, strictly better on "
        "one. Read as: 'these models are the rational picks; everything "
        "else is paying more for less.'"
    ),
}


def glossary_text(key: str) -> str:
    return GLOSSARY.get(key, key)
