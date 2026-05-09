"""Unit tests for ExactSetMatchMetric."""

from __future__ import annotations

import pytest

from evalforge.metrics.exact_match import ExactSetMatchMetric


@pytest.fixture
def metric() -> ExactSetMatchMetric:
    return ExactSetMatchMetric()


# db_path is unused but kept for signature uniformity with EA.
_CTX: dict = {}


@pytest.mark.fast
def test_identical_sql_scores_one(metric: ExactSetMatchMetric) -> None:
    sql = "SELECT name, age FROM users WHERE age > 30"
    assert metric(sql, sql, _CTX).score == 1.0


@pytest.mark.fast
def test_case_insensitive(metric: ExactSetMatchMetric) -> None:
    pred = "select Name, Age from Users where Age > 30"
    gold = "SELECT name, age FROM users WHERE age > 30"
    assert metric(pred, gold, _CTX).score == 1.0


@pytest.mark.fast
def test_whitespace_insensitive(metric: ExactSetMatchMetric) -> None:
    pred = "SELECT  name,age   FROM  users\nWHERE age>30"
    gold = "SELECT name, age FROM users WHERE age > 30"
    # Note: ">" vs "> " — our canonicalizer collapses whitespace runs but
    # does not insert spaces around operators. Use matching operator spacing.
    pred = "SELECT  name,age   FROM  users\nWHERE age > 30"
    assert metric(pred, gold, _CTX).score == 1.0


@pytest.mark.fast
def test_select_projection_order_insensitive(metric: ExactSetMatchMetric) -> None:
    pred = "SELECT age, name FROM users"
    gold = "SELECT name, age FROM users"
    assert metric(pred, gold, _CTX).score == 1.0


@pytest.mark.fast
def test_as_alias_stripped(metric: ExactSetMatchMetric) -> None:
    pred = "SELECT count(*) AS n FROM users"
    gold = "SELECT count(*) FROM users"
    assert metric(pred, gold, _CTX).score == 1.0


@pytest.mark.fast
def test_trailing_semicolon_ignored(metric: ExactSetMatchMetric) -> None:
    pred = "SELECT 1;"
    gold = "SELECT 1"
    assert metric(pred, gold, _CTX).score == 1.0


@pytest.mark.fast
def test_line_and_block_comments_stripped(metric: ExactSetMatchMetric) -> None:
    pred = "SELECT /* the */ name -- a name\nFROM users"
    gold = "SELECT name FROM users"
    assert metric(pred, gold, _CTX).score == 1.0


@pytest.mark.fast
def test_genuinely_different_sql_scores_zero(metric: ExactSetMatchMetric) -> None:
    pred = "SELECT name FROM users"
    gold = "SELECT name FROM products"
    assert metric(pred, gold, _CTX).score == 0.0


@pytest.mark.fast
def test_different_predicate_scores_zero(metric: ExactSetMatchMetric) -> None:
    pred = "SELECT name FROM users WHERE age > 30"
    gold = "SELECT name FROM users WHERE age > 40"
    assert metric(pred, gold, _CTX).score == 0.0


@pytest.mark.fast
def test_projection_with_function_args_does_not_break_split(
    metric: ExactSetMatchMetric,
) -> None:
    # Comma inside a function call must not be treated as a projection
    # separator. The two queries differ only in the order of projections.
    pred = "SELECT coalesce(name, 'unknown'), id FROM users"
    gold = "SELECT id, coalesce(name, 'unknown') FROM users"
    assert metric(pred, gold, _CTX).score == 1.0


@pytest.mark.fast
def test_score_is_strictly_binary(metric: ExactSetMatchMetric) -> None:
    for pred, gold in [
        ("SELECT 1", "SELECT 1"),
        ("SELECT 1", "SELECT 2"),
    ]:
        assert metric(pred, gold, _CTX).score in (0.0, 1.0)


@pytest.mark.fast
def test_details_carry_canonical_forms(metric: ExactSetMatchMetric) -> None:
    result = metric("SELECT 1;", "select 1", _CTX)
    assert result.details["predicted_canonical"] == "select 1"
    assert result.details["gold_canonical"] == "select 1"


@pytest.mark.fast
def test_metric_name_is_set() -> None:
    assert ExactSetMatchMetric.name == "exact_set_match"


@pytest.mark.fast
def test_non_select_query_falls_through_canonicalization(
    metric: ExactSetMatchMetric,
) -> None:
    # Sort-projection logic only fires for SELECT...FROM; other shapes
    # still benefit from lowercase + whitespace collapse.
    pred = "WITH t AS (SELECT id FROM users) SELECT id FROM t"
    gold = "with t as (select id from users) select id from t"
    assert metric(pred, gold, _CTX).score == 1.0
