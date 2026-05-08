"""Confidence intervals for evalforge headline numbers.

Two CIs ship today:

- ``bootstrap_ci`` — percentile bootstrap. Works for any sample mean
  on continuous data (component-F1, latency, cost). Default
  ``n_resamples=10000``; the calibration test verifies actual coverage
  matches the nominal level on synthetic distributions.
- ``wilson_ci`` — Wilson score interval for binomial proportions.
  Strongly preferred over percentile bootstrap when n is small (~< 30)
  *and* outcomes are binary, because the bootstrap under-covers in
  that regime. Use this for execution-accuracy reports on the
  adversarial set or any other small binary slice.

Both return a ``CIResult`` with ``mean`` (or ``proportion``), ``lo``,
``hi``, and ``method`` so reports can label the interval correctly.

The bootstrap is seeded by default. Determinism matters for the
reproducibility claim — same data + same seed = same CI bounds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict


class CIResult(BaseModel):
    """One confidence interval with provenance."""

    mean: float
    lo: float
    hi: float
    n: int
    method: str

    model_config = ConfigDict(frozen=True)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> CIResult:
    """Percentile bootstrap CI on the sample mean.

    Returns ``CIResult(method="percentile_bootstrap", ...)``. Empty input
    raises ``ValueError`` — a CI with zero observations has no
    meaningful interpretation and silent NaNs would propagate into
    reports.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires at least one observation")
    if not 0 < ci < 1:
        raise ValueError(f"ci must be in (0, 1); got {ci}")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[indices].mean(axis=1)

    alpha = 1.0 - ci
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return CIResult(
        mean=float(arr.mean()),
        lo=float(lo),
        hi=float(hi),
        n=int(arr.size),
        method="percentile_bootstrap",
    )


def wilson_ci(
    successes: int,
    n: int,
    *,
    ci: float = 0.95,
) -> CIResult:
    """Wilson score interval for a binomial proportion.

    Strongly preferred over percentile bootstrap when ``n`` is small
    and outcomes are binary. Coverage is well-calibrated down to
    n ≈ 10; the percentile bootstrap is not.
    """
    if n <= 0:
        raise ValueError("wilson_ci requires n >= 1")
    if not 0 <= successes <= n:
        raise ValueError(f"successes ({successes}) must be in [0, n] (n={n})")
    if not 0 < ci < 1:
        raise ValueError(f"ci must be in (0, 1); got {ci}")

    # z for two-sided CI at level ci
    alpha = 1.0 - ci
    z = math.sqrt(2.0) * _erfinv(1.0 - alpha)

    p_hat = successes / n
    denom = 1.0 + z * z / n
    centre = (p_hat + z * z / (2.0 * n)) / denom
    half_width = (z * math.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n))) / denom

    return CIResult(
        mean=float(p_hat),
        lo=float(max(0.0, centre - half_width)),
        hi=float(min(1.0, centre + half_width)),
        n=int(n),
        method="wilson_score",
    )


def _erfinv(x: float) -> float:
    """Inverse error function via scipy fallback if available, else Winitzki.

    For the standard 95% CI (z ≈ 1.959964) we just want a numerically
    stable scalar. ``math.erfinv`` doesn't exist in stdlib; scipy has
    ``scipy.special.erfinv`` which is exact, and we already depend on
    scipy. Fall back to a Winitzki approximation if scipy is missing.
    """
    try:
        from scipy.special import erfinv  # type: ignore[import-untyped]

        return float(erfinv(x))
    except ImportError:  # pragma: no cover - scipy is a hard dep
        # Winitzki approximation — accurate to ~1e-6 across [-1, 1].
        a = 0.147
        ln1mx2 = math.log(1.0 - x * x)
        first = 2.0 / (math.pi * a) + ln1mx2 / 2.0
        return math.copysign(math.sqrt(math.sqrt(first * first - ln1mx2 / a) - first), x)
