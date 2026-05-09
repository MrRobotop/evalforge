"""Tests for the pass_rate code-generation metric."""

from __future__ import annotations

import pytest

_ADD_TEST = (
    "def check(candidate):\n"
    "    assert candidate(1, 2) == 3\n"
    "    assert candidate(0, 0) == 0\n"
    "check(add)\n"
)


@pytest.mark.fast
def test_correct_candidate_scores_one() -> None:
    from evalforge.metrics.pass_rate import PassRateMetric

    metric = PassRateMetric()
    result = metric(
        "def add(a, b):\n    return a + b\n",
        "def add(a, b):\n    return a + b\n",
        {"test_code": _ADD_TEST, "entry_point": "add"},
    )
    assert result.score == 1.0
    assert result.details["error_class"] is None
    assert result.details["predicted_error"] is None
    assert result.details["predicted_timed_out"] is False


@pytest.mark.fast
def test_wrong_candidate_scores_zero_with_error_class() -> None:
    from evalforge.metrics.pass_rate import PassRateMetric

    metric = PassRateMetric()
    result = metric(
        "def add(a, b):\n    return a - b\n",  # wrong
        "def add(a, b):\n    return a + b\n",
        {"test_code": _ADD_TEST, "entry_point": "add"},
    )
    assert result.score == 0.0
    assert result.details["error_class"] == "wrong"
    assert "AssertionError" in (result.details["predicted_error"] or "")


@pytest.mark.fast
def test_syntax_error_classified_as_predicted_error() -> None:
    from evalforge.metrics.pass_rate import PassRateMetric

    metric = PassRateMetric()
    result = metric(
        "def add(a, b)\n    return a + b\n",  # missing colon
        "def add(a, b):\n    return a + b\n",
        {"test_code": _ADD_TEST, "entry_point": "add"},
    )
    assert result.score == 0.0
    assert result.details["error_class"] == "predicted_error"
    assert "SyntaxError" in (result.details["predicted_error"] or "")


@pytest.mark.fast
def test_timeout_classified_as_predicted_timeout() -> None:
    from evalforge.metrics.pass_rate import PassRateMetric

    metric = PassRateMetric(timeout_s=1.0)
    result = metric(
        "def add(a, b):\n    while True: pass\n",
        "def add(a, b):\n    return a + b\n",
        {"test_code": "add(1, 2)\n", "entry_point": "add"},
    )
    assert result.score == 0.0
    assert result.details["error_class"] == "predicted_timeout"
    assert result.details["predicted_timed_out"] is True


@pytest.mark.fast
def test_missing_ctx_keys_raise_loudly() -> None:
    """A misconfigured ctx (missing test_code or entry_point) should
    NOT silently score 0 -- that would look like a model failure rather
    than a config bug. Raise instead."""
    from evalforge.metrics.pass_rate import PassRateMetric

    metric = PassRateMetric()
    with pytest.raises(KeyError) as exc:
        metric(
            "def add(a, b):\n    return a + b\n",
            "def add(a, b):\n    return a + b\n",
            {"entry_point": "add"},  # missing test_code
        )
    assert "test_code" in str(exc.value)


@pytest.mark.fast
def test_score_is_strictly_binary() -> None:
    """pass_rate is a binary metric -> aggregator picks Wilson over
    bootstrap when n < 30. The score must be exactly {0.0, 1.0}."""
    from evalforge.metrics.pass_rate import PassRateMetric

    metric = PassRateMetric()
    pass_score = metric(
        "def f():\n    return 1\n",
        "def f():\n    return 1\n",
        {"test_code": "assert f() == 1\n", "entry_point": "f"},
    ).score
    fail_score = metric(
        "def f():\n    return 0\n",
        "def f():\n    return 1\n",
        {"test_code": "assert f() == 1\n", "entry_point": "f"},
    ).score
    assert pass_score in (0.0, 1.0)
    assert fail_score in (0.0, 1.0)
    assert pass_score == 1.0
    assert fail_score == 0.0
