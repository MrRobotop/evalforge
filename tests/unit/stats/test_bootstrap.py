"""Tests for bootstrap_ci and wilson_ci, including coverage calibration."""

from __future__ import annotations

import numpy as np
import pytest

from evalforge.stats.bootstrap import CIResult, bootstrap_ci, wilson_ci


@pytest.mark.fast
def test_bootstrap_ci_returns_typed_result() -> None:
    r = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert isinstance(r, CIResult)
    assert r.method == "percentile_bootstrap"
    assert r.n == 5


@pytest.mark.fast
def test_bootstrap_ci_mean_is_sample_mean() -> None:
    r = bootstrap_ci([1.0, 2.0, 3.0])
    assert r.mean == pytest.approx(2.0)


@pytest.mark.fast
def test_bootstrap_ci_brackets_the_mean() -> None:
    r = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert r.lo <= r.mean <= r.hi


@pytest.mark.fast
def test_bootstrap_ci_deterministic_with_same_seed() -> None:
    a = bootstrap_ci([0.0, 1.0] * 50, seed=42)
    b = bootstrap_ci([0.0, 1.0] * 50, seed=42)
    assert a == b


@pytest.mark.fast
def test_bootstrap_ci_different_seeds_can_differ() -> None:
    # Use continuous data so two seeds produce distinct quantile bounds.
    rng = np.random.default_rng(seed=0)
    sample = rng.normal(0.0, 1.0, size=50).tolist()
    a = bootstrap_ci(sample, seed=1)
    b = bootstrap_ci(sample, seed=2)
    assert a.mean == b.mean
    assert (a.lo, a.hi) != (b.lo, b.hi)


@pytest.mark.fast
def test_bootstrap_ci_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        bootstrap_ci([])


@pytest.mark.fast
def test_bootstrap_ci_invalid_level_raises() -> None:
    with pytest.raises(ValueError, match="must be in"):
        bootstrap_ci([1.0, 2.0], ci=1.0)
    with pytest.raises(ValueError, match="must be in"):
        bootstrap_ci([1.0, 2.0], ci=0.0)


@pytest.mark.fast
def test_bootstrap_ci_calibration_on_normal() -> None:
    """Calibration test: 95% CI should cover the true mean ~95% of the time.

    For a Normal(0, 1) distribution sampled at n=50, draw 200 independent
    samples; the fraction of CIs containing 0 should be near 0.95. We
    accept [0.88, 1.0] — a band wide enough to keep the test stable
    across CI seeds while still flagging gross mis-calibration.
    """
    rng = np.random.default_rng(seed=0)
    n_trials = 200
    contains_truth = 0
    for trial in range(n_trials):
        sample = rng.normal(loc=0.0, scale=1.0, size=50)
        ci = bootstrap_ci(sample, n_resamples=2000, seed=trial)
        if ci.lo <= 0.0 <= ci.hi:
            contains_truth += 1
    coverage = contains_truth / n_trials
    assert 0.88 <= coverage <= 1.0, f"coverage={coverage:.3f}; expected ~0.95"


@pytest.mark.fast
def test_bootstrap_ci_constant_data_has_zero_width() -> None:
    r = bootstrap_ci([0.7] * 30)
    assert r.lo == pytest.approx(r.hi)
    assert r.mean == pytest.approx(0.7)


# ---------- wilson_ci ----------


@pytest.mark.fast
def test_wilson_ci_returns_typed_result() -> None:
    r = wilson_ci(7, 10)
    assert isinstance(r, CIResult)
    assert r.method == "wilson_score"
    assert r.n == 10


@pytest.mark.fast
def test_wilson_ci_proportion_is_p_hat() -> None:
    r = wilson_ci(35, 100)
    assert r.mean == pytest.approx(0.35)


@pytest.mark.fast
def test_wilson_ci_brackets_the_proportion() -> None:
    r = wilson_ci(35, 100)
    assert r.lo <= r.mean <= r.hi


@pytest.mark.fast
def test_wilson_ci_clamps_to_unit_interval() -> None:
    # All successes → upper = 1.0; no successes → lower = 0.0.
    r_all = wilson_ci(50, 50)
    assert r_all.hi == 1.0
    r_none = wilson_ci(0, 50)
    assert r_none.lo == 0.0


@pytest.mark.fast
def test_wilson_ci_known_value() -> None:
    # Hand-computed Wilson 95% CI for 35/100 is approximately
    # [0.262, 0.450]. The exact value depends on the z-score used
    # (z = 1.959964 for 95%). Tolerate +-0.005.
    r = wilson_ci(35, 100, ci=0.95)
    assert r.lo == pytest.approx(0.262, abs=5e-3)
    assert r.hi == pytest.approx(0.450, abs=5e-3)


@pytest.mark.fast
def test_wilson_ci_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="n >= 1"):
        wilson_ci(0, 0)
    with pytest.raises(ValueError, match="successes"):
        wilson_ci(11, 10)
    with pytest.raises(ValueError, match="successes"):
        wilson_ci(-1, 10)
    with pytest.raises(ValueError, match="ci must be"):
        wilson_ci(5, 10, ci=2.0)


@pytest.mark.fast
def test_wilson_ci_calibration_on_binomial() -> None:
    """Wilson 95% CI should cover the true proportion ~95% of the time."""
    rng = np.random.default_rng(seed=0)
    n_trials = 300
    n = 30  # small-sample regime where Wilson is preferred over bootstrap
    p_true = 0.6
    contains_truth = 0
    for _ in range(n_trials):
        successes = int(rng.binomial(n, p_true))
        ci = wilson_ci(successes, n)
        if ci.lo <= p_true <= ci.hi:
            contains_truth += 1
    coverage = contains_truth / n_trials
    assert 0.90 <= coverage <= 1.0, f"coverage={coverage:.3f}; expected ~0.95"


@pytest.mark.fast
def test_ci_result_is_frozen() -> None:
    from pydantic import ValidationError

    r = wilson_ci(5, 10)
    with pytest.raises(ValidationError):
        r.lo = 0.0  # type: ignore[misc]
