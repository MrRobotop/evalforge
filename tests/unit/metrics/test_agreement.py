"""Tests for Cohen's kappa, percent agreement, and JudgeAgreement."""

from __future__ import annotations

import math

import pytest

from evalforge.metrics.agreement import JudgeAgreement, cohens_kappa, evaluate_judge


@pytest.mark.fast
def test_kappa_perfect_agreement_with_variance() -> None:
    rater1 = [True, False, True, False, True]
    rater2 = [True, False, True, False, True]
    assert cohens_kappa(rater1, rater2) == pytest.approx(1.0)


@pytest.mark.fast
def test_kappa_perfect_disagreement_is_negative_one() -> None:
    rater1 = [True, False, True, False]
    rater2 = [False, True, False, True]
    assert cohens_kappa(rater1, rater2) == pytest.approx(-1.0)


@pytest.mark.fast
def test_kappa_constant_labels_returns_nan() -> None:
    # No variance → chance agreement = 1.0 → kappa undefined.
    rater1 = [True, True, True, True]
    rater2 = [True, True, True, True]
    assert math.isnan(cohens_kappa(rater1, rater2))


@pytest.mark.fast
def test_kappa_known_value() -> None:
    # Hand-computed: rater1 = [T,T,T,F,F], rater2 = [T,T,F,F,T]
    # n=5, n_agree=3, p_o=0.6
    # rater1: 3/5 pos; rater2: 3/5 pos
    # p_e = 0.6*0.6 + 0.4*0.4 = 0.36 + 0.16 = 0.52
    # kappa = (0.6 - 0.52) / (1 - 0.52) = 0.08 / 0.48 = 0.16667
    rater1 = [True, True, True, False, False]
    rater2 = [True, True, False, False, True]
    assert cohens_kappa(rater1, rater2) == pytest.approx(1 / 6, abs=1e-9)


@pytest.mark.fast
def test_kappa_empty_input_returns_nan() -> None:
    assert math.isnan(cohens_kappa([], []))


@pytest.mark.fast
def test_kappa_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="equal length"):
        cohens_kappa([True], [True, False])


@pytest.mark.fast
def test_evaluate_judge_drops_abstentions_from_kappa() -> None:
    judge = [True, False, None, True]  # one abstention
    human = [True, False, True, True]
    agree = evaluate_judge(judge, human)
    assert agree.n_total == 4
    assert agree.n_paired == 3
    assert agree.n_abstained == 1
    # Paired: (T,T), (F,F), (T,T) → all agree → percent_agreement = 1.0
    assert agree.percent_agreement == pytest.approx(1.0)


@pytest.mark.fast
def test_evaluate_judge_false_positive_and_negative_rates() -> None:
    # Judge says correct, human says incorrect → FP
    # Judge says incorrect, human says correct → FN
    judge = [True, True, False, False, True, False]
    human = [True, False, False, True, True, False]
    agree = evaluate_judge(judge, human)
    # Negatives in human: indices 1, 2, 5 → 3. FP at index 1 → FPR = 1/3.
    assert agree.false_positive_rate == pytest.approx(1 / 3)
    # Positives in human: indices 0, 3, 4 → 3. FN at index 3 → FNR = 1/3.
    assert agree.false_negative_rate == pytest.approx(1 / 3)


@pytest.mark.fast
def test_evaluate_judge_all_abstained_returns_nan_metrics() -> None:
    judge = [None, None, None]
    human = [True, False, True]
    agree = evaluate_judge(judge, human)
    assert agree.n_paired == 0
    assert agree.n_abstained == 3
    assert math.isnan(agree.percent_agreement)
    assert math.isnan(agree.kappa)


@pytest.mark.fast
def test_evaluate_judge_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="equal length"):
        evaluate_judge([True], [True, False])


@pytest.mark.fast
def test_evaluate_judge_no_negatives_in_human_labels_yields_nan_fpr() -> None:
    # All humans say True → FPR is undefined (no negatives to divide by).
    judge = [True, True, False]
    human = [True, True, True]
    agree = evaluate_judge(judge, human)
    assert math.isnan(agree.false_positive_rate)
    # FNR is well-defined (3 positives, 1 false negative).
    assert agree.false_negative_rate == pytest.approx(1 / 3)


@pytest.mark.fast
def test_judge_agreement_is_frozen() -> None:
    from pydantic import ValidationError

    a = JudgeAgreement(
        n_total=1,
        n_paired=1,
        n_abstained=0,
        percent_agreement=1.0,
        kappa=1.0,
        false_positive_rate=0.0,
        false_negative_rate=0.0,
    )
    with pytest.raises(ValidationError):
        a.kappa = 0.5  # type: ignore[misc]
