"""Tests for mcnemar_test and paired_bootstrap_diff."""

from __future__ import annotations

import numpy as np
import pytest

from evalforge.stats.paired import (
    McNemarResult,
    PairedDiffResult,
    mcnemar_test,
    paired_bootstrap_diff,
)

# ---------- mcnemar_test ----------


@pytest.mark.fast
def test_mcnemar_returns_typed_result() -> None:
    r = mcnemar_test([True, False, True], [True, True, False])
    assert isinstance(r, McNemarResult)
    assert r.method == "mcnemar_exact"


@pytest.mark.fast
def test_mcnemar_full_agreement_returns_p_one() -> None:
    a = [True, False, True, False]
    r = mcnemar_test(a, a)
    assert r.p_value == 1.0
    assert r.statistic == 0.0
    assert r.n_a_correct_b_wrong == 0
    assert r.n_a_wrong_b_correct == 0


@pytest.mark.fast
def test_mcnemar_counts_discordant_pairs() -> None:
    # a=T b=F at indices 0, 2 → n_a_only = 2
    # a=F b=T at indices 1     → n_b_only = 1
    a = [True, False, True, True, False]
    b = [False, True, False, True, False]
    r = mcnemar_test(a, b)
    assert r.n_a_correct_b_wrong == 2
    assert r.n_a_wrong_b_correct == 1


@pytest.mark.fast
def test_mcnemar_p_value_in_unit_interval() -> None:
    a = [True] * 50 + [False] * 50
    b = [False] * 25 + [True] * 25 + [True] * 50
    r = mcnemar_test(a, b)
    assert 0.0 <= r.p_value <= 1.0


@pytest.mark.fast
def test_mcnemar_known_two_sided_p() -> None:
    # 5 discordant pairs, all favor a → smaller=0, n_disc=5, p_value should
    # be 2 * P(X<=0 | n=5, p=0.5) = 2 * (0.5)**5 = 2/32 = 0.0625.
    a = [True] * 5 + [True, True, True, True, True]
    b = [False] * 5 + [True, True, True, True, True]
    # First 5 examples: a correct, b wrong; last 5: both correct.
    r = mcnemar_test(a, b)
    assert r.n_a_correct_b_wrong == 5
    assert r.n_a_wrong_b_correct == 0
    assert r.p_value == pytest.approx(2.0 * (0.5**5))


@pytest.mark.fast
def test_mcnemar_truthy_inputs_treated_as_bool() -> None:
    a = [1, 0, 1, 0]
    b = [0, 0, 1, 0]
    r = mcnemar_test(a, b)
    # Discordant: index 0 (a=1, b=0) → 1 a-only, 0 b-only.
    assert r.n_a_correct_b_wrong == 1
    assert r.n_a_wrong_b_correct == 0


@pytest.mark.fast
def test_mcnemar_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="equal length"):
        mcnemar_test([True], [True, False])


@pytest.mark.fast
def test_mcnemar_symmetric_discordant_yields_p_one() -> None:
    # Equal discordants → smaller = n_disc/2 → p = 2 * P(X<=n_disc/2) = 1
    a = [True, False]
    b = [False, True]
    r = mcnemar_test(a, b)
    assert r.n_a_correct_b_wrong == r.n_a_wrong_b_correct == 1
    assert r.p_value == pytest.approx(1.0)


# ---------- paired_bootstrap_diff ----------


@pytest.mark.fast
def test_paired_bootstrap_returns_typed_result() -> None:
    r = paired_bootstrap_diff([1.0, 2.0, 3.0], [0.5, 1.5, 2.5])
    assert isinstance(r, PairedDiffResult)
    assert r.method == "paired_bootstrap"
    assert r.n == 3


@pytest.mark.fast
def test_paired_bootstrap_mean_diff_is_mean_of_differences() -> None:
    a = [1.0, 2.0, 3.0]
    b = [0.5, 1.5, 2.5]
    r = paired_bootstrap_diff(a, b)
    assert r.mean_diff == pytest.approx(0.5)


@pytest.mark.fast
def test_paired_bootstrap_brackets_mean_diff() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 1.0, size=50).tolist()
    b = rng.normal(0.5, 1.0, size=50).tolist()
    r = paired_bootstrap_diff(a, b)
    assert r.lo <= r.mean_diff <= r.hi


@pytest.mark.fast
def test_paired_bootstrap_zero_diff_ci_brackets_zero() -> None:
    a = [0.5, 0.6, 0.7, 0.8]
    r = paired_bootstrap_diff(a, a)
    assert r.mean_diff == 0.0
    assert r.lo == 0.0 == r.hi


@pytest.mark.fast
def test_paired_bootstrap_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap_diff([1.0], [1.0, 2.0])


@pytest.mark.fast
def test_paired_bootstrap_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        paired_bootstrap_diff([], [])


@pytest.mark.fast
def test_paired_bootstrap_invalid_level_raises() -> None:
    with pytest.raises(ValueError, match="must be in"):
        paired_bootstrap_diff([1.0, 2.0], [0.5, 1.5], ci=1.0)


@pytest.mark.fast
def test_paired_bootstrap_calibration_on_known_diff() -> None:
    """Synthetic test: A draws from N(0.7, 0.1), B from N(0.5, 0.1)
    on the same examples (with shared noise). Mean diff is 0.2; the
    paired bootstrap CI should bracket 0.2 over 95% of trials."""
    rng = np.random.default_rng(0)
    n_trials = 200
    n_per_trial = 40
    contains_truth = 0
    for trial in range(n_trials):
        # Shared example-level noise term — this is what makes paired
        # tests more powerful than unpaired.
        shared = rng.normal(0.0, 0.05, size=n_per_trial)
        a = 0.7 + shared + rng.normal(0.0, 0.05, size=n_per_trial)
        b = 0.5 + shared + rng.normal(0.0, 0.05, size=n_per_trial)
        r = paired_bootstrap_diff(a.tolist(), b.tolist(), n_resamples=2000, seed=trial)
        if r.lo <= 0.2 <= r.hi:
            contains_truth += 1
    coverage = contains_truth / n_trials
    assert 0.88 <= coverage <= 1.0, f"coverage={coverage:.3f}"


@pytest.mark.fast
def test_paired_bootstrap_deterministic_with_seed() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 1.0, size=20).tolist()
    b = rng.normal(0.0, 1.0, size=20).tolist()
    r1 = paired_bootstrap_diff(a, b, seed=42)
    r2 = paired_bootstrap_diff(a, b, seed=42)
    assert r1 == r2


@pytest.mark.fast
def test_results_are_frozen() -> None:
    from pydantic import ValidationError

    r = mcnemar_test([True], [True])
    with pytest.raises(ValidationError):
        r.p_value = 0.0  # type: ignore[misc]
    rb = paired_bootstrap_diff([1.0], [1.0])
    with pytest.raises(ValidationError):
        rb.mean_diff = 1.0  # type: ignore[misc]


@pytest.mark.fast
def test_binom_cdf_known_values() -> None:
    from evalforge.stats.paired import _binom_cdf

    # P(X <= 2 | n=4, p=0.5) = (1+4+6)/16 = 0.6875
    assert _binom_cdf(2, 4, 0.5) == pytest.approx(0.6875)
    # P(X <= 5 | n=5, p=0.5) = 1.0
    assert _binom_cdf(5, 5, 0.5) == pytest.approx(1.0)
    # P(X <= -1 | ...) = 0 (vacuous)
    assert _binom_cdf(-1, 5, 0.5) == 0.0
    # Sanity: matches scipy when available.
    try:
        from scipy.stats import binom

        for k in range(0, 6):
            assert _binom_cdf(k, 5, 0.5) == pytest.approx(binom.cdf(k, 5, 0.5), abs=1e-12)
    except ImportError:  # pragma: no cover
        pass
