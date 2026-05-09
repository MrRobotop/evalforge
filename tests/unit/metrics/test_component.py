"""Unit tests for ComponentMatchMetric."""

from __future__ import annotations

import math

import pytest

from evalforge.metrics.component import ComponentMatchMetric


@pytest.fixture
def metric() -> ComponentMatchMetric:
    return ComponentMatchMetric()


_CTX: dict = {}


@pytest.mark.fast
def test_identical_sql_scores_one_with_all_clauses_perfect(
    metric: ComponentMatchMetric,
) -> None:
    sql = (
        "SELECT name, age FROM users WHERE age > 30 GROUP BY name HAVING count(*) > 1 ORDER BY name"
    )
    result = metric(sql, sql, _CTX)
    assert result.score == 1.0
    for clause_name, f1 in result.details["per_clause_f1"].items():
        assert f1 == 1.0, f"{clause_name} should be perfect"


@pytest.mark.fast
def test_disjoint_select_projections_score_zero_select_f1(
    metric: ComponentMatchMetric,
) -> None:
    pred = "SELECT id FROM users"
    gold = "SELECT name FROM users"
    result = metric(pred, gold, _CTX)
    assert result.details["per_clause_f1"]["select"] == 0.0
    # Only SELECT contributes; mean = 0.0.
    assert result.score == 0.0


@pytest.mark.fast
def test_subset_select_yields_two_thirds_f1(metric: ComponentMatchMetric) -> None:
    pred = "SELECT id FROM users"  # 1 of 2 gold projections
    gold = "SELECT id, name FROM users"
    result = metric(pred, gold, _CTX)
    # precision = 1/1 = 1.0, recall = 1/2 = 0.5, F1 = 2*1*0.5/1.5 = 0.667
    assert math.isclose(result.details["per_clause_f1"]["select"], 2 / 3, abs_tol=1e-9)


@pytest.mark.fast
def test_select_match_where_mismatch_averages_to_half(
    metric: ComponentMatchMetric,
) -> None:
    pred = "SELECT name FROM users WHERE age > 30"
    gold = "SELECT name FROM users WHERE age > 50"
    result = metric(pred, gold, _CTX)
    per_clause = result.details["per_clause_f1"]
    assert per_clause["select"] == 1.0
    assert per_clause["where"] == 0.0
    assert result.score == 0.5


@pytest.mark.fast
def test_predicted_missing_where_clause_scores_zero_where(
    metric: ComponentMatchMetric,
) -> None:
    pred = "SELECT name FROM users"
    gold = "SELECT name FROM users WHERE age > 30"
    result = metric(pred, gold, _CTX)
    per_clause = result.details["per_clause_f1"]
    assert per_clause["select"] == 1.0
    assert per_clause["where"] == 0.0
    assert result.score == 0.5


@pytest.mark.fast
def test_clauses_absent_on_both_sides_excluded_from_mean(
    metric: ComponentMatchMetric,
) -> None:
    # Neither query has GROUP BY / HAVING / ORDER BY; the score must come
    # from SELECT and WHERE only (both perfect → 1.0).
    sql = "SELECT name FROM users WHERE age > 30"
    result = metric(sql, sql, _CTX)
    assert set(result.details["per_clause_f1"].keys()) == {"select", "where"}
    assert result.score == 1.0


@pytest.mark.fast
def test_where_and_order_paren_aware(metric: ComponentMatchMetric) -> None:
    # AND inside parentheses must not be split as a top-level token.
    pred = "SELECT id FROM users WHERE (a = 1 OR b = 2) AND c = 3"
    gold = "SELECT id FROM users WHERE c = 3 AND (a = 1 OR b = 2)"
    result = metric(pred, gold, _CTX)
    # Two top-level AND-tokens on each side; same set after sort.
    assert result.details["per_clause_f1"]["where"] == 1.0
    assert result.score == 1.0


@pytest.mark.fast
def test_order_by_direction_affects_token_match(
    metric: ComponentMatchMetric,
) -> None:
    # "id" vs "id desc" are different tokens — direction is part of the
    # clause's syntactic content for component matching.
    pred = "SELECT id FROM users ORDER BY id"
    gold = "SELECT id FROM users ORDER BY id DESC"
    result = metric(pred, gold, _CTX)
    assert result.details["per_clause_f1"]["order by"] == 0.0


@pytest.mark.fast
def test_score_is_in_unit_interval(metric: ComponentMatchMetric) -> None:
    for pred, gold in [
        ("SELECT 1", "SELECT 1"),
        ("SELECT id FROM users", "SELECT name FROM users"),
        ("SELECT name FROM users WHERE a=1", "SELECT name FROM users WHERE b=2"),
    ]:
        s = metric(pred, gold, _CTX).score
        assert 0.0 <= s <= 1.0


@pytest.mark.fast
def test_metric_name_is_set() -> None:
    assert ComponentMatchMetric.name == "component_match"


@pytest.mark.fast
def test_details_carries_extracted_clauses(metric: ComponentMatchMetric) -> None:
    result = metric(
        "SELECT a FROM t WHERE x = 1",
        "SELECT a FROM t WHERE x = 1",
        _CTX,
    )
    assert result.details["predicted_clauses"]["select"] == ["a"]
    assert result.details["predicted_clauses"]["where"] == ["x = 1"]


@pytest.mark.fast
def test_no_tracked_clauses_falls_back_to_one(metric: ComponentMatchMetric) -> None:
    # SELECT 1 has a SELECT clause but no FROM/WHERE/etc; the SELECT
    # clause IS tracked, so the score uses it. Use a degenerate case to
    # exercise the vacuous-1.0 fallback: identical, no tracked clauses
    # populated. Crafting that requires literally identical queries that
    # have only SELECT — and those *do* contribute. So the only path to
    # the fallback is no tracked clauses populated on either side, which
    # cannot happen for a syntactically valid SELECT statement. Verify
    # the fallback by passing trivially empty inputs.
    result = metric("", "", _CTX)
    assert result.score == 1.0


@pytest.mark.fast
def test_tokenize_unknown_clause_returns_body_as_single_token() -> None:
    # Direct exercise of the defensive fallback in _tokenize for clause
    # names outside the tracked/handled sets. Reachable only via direct
    # call, but kept as a guard against future bugs that route an
    # unexpected clause through _tokenize.
    from evalforge.metrics.component import _tokenize

    assert _tokenize("limit", "10") == ["10"]


@pytest.mark.fast
def test_disjoint_non_empty_sets_yield_zero_f1(metric: ComponentMatchMetric) -> None:
    # Both sides have non-empty WHERE clauses with disjoint tokens; this
    # exercises the precision+recall==0 branch of _set_f1.
    pred = "SELECT id FROM users WHERE a = 1 AND b = 2"
    gold = "SELECT id FROM users WHERE c = 3 AND d = 4"
    result = metric(pred, gold, _CTX)
    assert result.details["per_clause_f1"]["where"] == 0.0


@pytest.mark.fast
def test_set_f1_vacuous_match_on_two_empty_sets() -> None:
    # The metric's main loop filters this case out before calling _set_f1,
    # but the helper's contract still says "two empty sets are perfectly
    # matched". Exercising it directly guards against future callers.
    from evalforge.metrics.component import _set_f1

    assert _set_f1([], []) == 1.0
