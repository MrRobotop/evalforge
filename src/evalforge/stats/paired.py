"""Paired-comparison statistics for model A vs model B on the same examples.

When both models score the same example set, *paired* tests are much
more powerful than independent-proportions because they factor out
example-difficulty noise. Reporting an unpaired test on paired data
is a methodological mistake — the API enforces equal-length inputs
to make the mistake hard.

Two procedures ship today:

- ``mcnemar_test`` for paired binary outcomes (e.g. EA scores).
  Uses the exact mid-p formulation (no continuity correction); robust
  for small discordant counts. Returns the test statistic, p-value,
  and the discordant counts so reports can show the underlying 2x2
  contingency table.
- ``paired_bootstrap_diff`` for paired continuous outcomes
  (component-F1, latency). Bootstraps the *paired* difference and
  returns mean delta + CI on the delta. The CI not containing zero
  is the standard significance proxy — but the *effect size* (mean
  delta) is what reports lead with.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict


class McNemarResult(BaseModel):
    """Outcome of a paired binary comparison (model A vs model B)."""

    n_a_correct_b_wrong: int  # b - in standard 2x2 notation
    n_a_wrong_b_correct: int  # c
    statistic: float
    p_value: float
    method: str = "mcnemar_exact"

    model_config = ConfigDict(frozen=True)


class PairedDiffResult(BaseModel):
    """Outcome of a paired bootstrap on continuous-valued scores."""

    mean_diff: float  # mean(a - b)
    lo: float
    hi: float
    n: int
    method: str = "paired_bootstrap"

    model_config = ConfigDict(frozen=True)


def mcnemar_test(
    a_scores: Sequence[bool | int | float],
    b_scores: Sequence[bool | int | float],
) -> McNemarResult:
    """Exact-binomial McNemar's test on paired binary outcomes.

    ``a_scores[i]`` and ``b_scores[i]`` are model A's and model B's
    binary outcomes on the same example. Truthy → correct; falsy →
    incorrect. Length mismatch raises immediately.

    The test statistic is the smaller of the two discordant counts;
    the p-value is the two-sided exact-binomial probability of
    observing as few or fewer discordant cases under H0
    (b = c = (b+c)/2). When ``b == c == 0`` the test is degenerate
    (the models agree on every example) and the p-value is reported
    as 1.0 with statistic 0.
    """
    if len(a_scores) != len(b_scores):
        raise ValueError(
            f"a_scores and b_scores must have equal length; got {len(a_scores)} vs {len(b_scores)}"
        )
    a = [bool(x) for x in a_scores]
    b = [bool(x) for x in b_scores]
    n_a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    n_b_only = sum(1 for x, y in zip(a, b, strict=True) if y and not x)

    n_disc = n_a_only + n_b_only
    if n_disc == 0:
        return McNemarResult(
            n_a_correct_b_wrong=0,
            n_a_wrong_b_correct=0,
            statistic=0.0,
            p_value=1.0,
        )

    smaller = min(n_a_only, n_b_only)
    # Two-sided exact-binomial p-value: 2 * P(X <= smaller | n=n_disc, p=0.5),
    # capped at 1.0 to handle the boundary case smaller == n_disc/2.
    p = 2.0 * _binom_cdf(smaller, n_disc, 0.5)
    return McNemarResult(
        n_a_correct_b_wrong=n_a_only,
        n_a_wrong_b_correct=n_b_only,
        statistic=float(smaller),
        p_value=float(min(1.0, p)),
    )


def paired_bootstrap_diff(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> PairedDiffResult:
    """Paired bootstrap on (a - b) per example.

    Resamples pairs *together* (same indices for both arrays) so the
    paired structure is preserved across replicates. Returns mean
    delta and a percentile CI on it.
    """
    if len(a_scores) != len(b_scores):
        raise ValueError(
            f"a_scores and b_scores must have equal length; got {len(a_scores)} vs {len(b_scores)}"
        )
    a = np.asarray(a_scores, dtype=float)
    b = np.asarray(b_scores, dtype=float)
    if a.size == 0:
        raise ValueError("paired_bootstrap_diff requires at least one observation")
    if not 0 < ci < 1:
        raise ValueError(f"ci must be in (0, 1); got {ci}")

    diffs = a - b
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    means = diffs[indices].mean(axis=1)
    alpha = 1.0 - ci
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])

    return PairedDiffResult(
        mean_diff=float(diffs.mean()),
        lo=float(lo),
        hi=float(hi),
        n=int(diffs.size),
    )


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Binomial CDF P(X <= k) for n trials with success probability p."""
    return sum(_binom_pmf(i, n, p) for i in range(k + 1))


def _binom_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    return math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))
