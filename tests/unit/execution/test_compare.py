"""Unit tests for the result-equivalence comparator."""

from __future__ import annotations

import pytest

from evalforge.execution.compare import EquivalenceReport, results_equivalent
from evalforge.execution.sandbox import QueryResult


def _make(
    rows: tuple[tuple[object, ...], ...] = (),
    columns: tuple[str, ...] = (),
    *,
    error: str | None = None,
) -> QueryResult:
    return QueryResult(
        rows=rows,
        columns=columns,
        row_count=len(rows),
        elapsed_ms=1.0,
        error=error,
    )


@pytest.mark.fast
def test_identical_results_are_equivalent() -> None:
    pred = _make(((1, "Ada"), (2, "Bo")), ("id", "name"))
    gold = _make(((1, "Ada"), (2, "Bo")), ("id", "name"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, name FROM users ORDER BY id")

    assert isinstance(report, EquivalenceReport)
    assert report.equivalent is True
    assert report.reason is None


@pytest.mark.fast
def test_predicted_errored_is_not_equivalent() -> None:
    pred = _make(error="syntax: SLECT")
    gold = _make(((1,),), ("id",))

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is False
    assert report.reason is not None
    assert "predicted errored" in report.reason
    assert "syntax: SLECT" in report.reason


@pytest.mark.fast
def test_gold_errored_is_not_equivalent() -> None:
    pred = _make(((1,),), ("id",))
    gold = _make(error="boom")

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is False
    assert "gold errored" in (report.reason or "")
    assert "boom" in (report.reason or "")


@pytest.mark.fast
def test_both_errored_is_not_equivalent_and_reason_carries_both() -> None:
    pred = _make(error="bad pred")
    gold = _make(error="bad gold")

    report = results_equivalent(pred, gold, gold_sql="SELECT 1")

    assert report.equivalent is False
    assert "both errored" in (report.reason or "")
    assert "bad pred" in (report.reason or "")
    assert "bad gold" in (report.reason or "")


@pytest.mark.fast
def test_different_column_count_not_equivalent() -> None:
    pred = _make(((1, "Ada", 36),), ("id", "name", "age"))
    gold = _make(((1, "Ada"),), ("id", "name"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, name FROM users")

    assert report.equivalent is False
    assert "column count" in (report.reason or "")


@pytest.mark.fast
def test_different_column_names_not_equivalent_and_reason_names_index() -> None:
    pred = _make(((1, 36),), ("id", "mean"))
    gold = _make(((1, 36),), ("id", "avg"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, avg FROM ...")

    assert report.equivalent is False
    reason = report.reason or ""
    assert "column[1]" in reason
    assert "'mean'" in reason and "'avg'" in reason


@pytest.mark.fast
def test_column_names_compare_after_whitespace_strip() -> None:
    pred = _make(((1,),), ("id",))
    gold = _make(((1,),), ("id ",))  # trailing space

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is True


@pytest.mark.fast
def test_different_row_count_not_equivalent() -> None:
    pred = _make(((1,), (2,)), ("id",))
    gold = _make(((1,),), ("id",))

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is False
    assert "row count" in (report.reason or "")


@pytest.mark.fast
def test_none_equals_none_in_cells() -> None:
    pred = _make(((1, None),), ("id", "name"))
    gold = _make(((1, None),), ("id", "name"))

    assert results_equivalent(pred, gold, gold_sql="SELECT id, name FROM x").equivalent


@pytest.mark.fast
def test_none_vs_zero_not_equivalent() -> None:
    pred = _make(((None,),), ("v",))
    gold = _make(((0,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_floats_within_default_rel_tol_equivalent() -> None:
    pred = _make(((1.0000001,),), ("v",))
    gold = _make(((1.0,),), ("v",))

    assert results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_floats_outside_rel_tol_not_equivalent() -> None:
    pred = _make(((1.01,),), ("v",))
    gold = _make(((1.0,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_nan_never_equal_to_nan() -> None:
    nan = float("nan")
    pred = _make(((nan,),), ("v",))
    gold = _make(((nan,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_bool_true_does_not_equal_int_one() -> None:
    pred = _make(((True,),), ("v",))
    gold = _make(((1,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_bool_true_equals_bool_true() -> None:
    pred = _make(((True,),), ("v",))
    gold = _make(((True,),), ("v",))

    assert results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_strings_case_sensitive_by_default() -> None:
    pred = _make((("Ada",),), ("name",))
    gold = _make((("ada",),), ("name",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT name FROM x").equivalent


@pytest.mark.fast
def test_strings_case_insensitive_when_flag_off() -> None:
    pred = _make((("Ada",),), ("name",))
    gold = _make((("ada",),), ("name",))

    report = results_equivalent(
        pred, gold, gold_sql="SELECT name FROM x", case_sensitive_strings=False
    )
    assert report.equivalent is True


@pytest.mark.fast
def test_int_one_does_not_equal_string_one() -> None:
    pred = _make(((1,),), ("v",))
    gold = _make((("1",),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_same_data_different_row_order_equivalent_when_no_order_by() -> None:
    pred = _make(((2, "Bo"), (1, "Ada"), (3, "Cy")), ("id", "name"))
    gold = _make(((1, "Ada"), (2, "Bo"), (3, "Cy")), ("id", "name"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, name FROM users")

    assert report.equivalent is True


@pytest.mark.fast
def test_multiset_respects_duplicates() -> None:
    pred = _make(((1,), (1,), (2,)), ("v",))
    gold = _make(((1,), (2,), (2,)), ("v",))  # different bag

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_order_by_in_gold_makes_row_order_significant() -> None:
    pred = _make(((2,), (1,), (3,)), ("id",))
    gold = _make(((1,), (2,), (3,)), ("id",))

    sql = "SELECT id FROM users ORDER BY id"
    report = results_equivalent(pred, gold, gold_sql=sql)

    assert report.equivalent is False


@pytest.mark.fast
def test_order_by_only_in_subquery_does_not_make_outer_order_significant() -> None:
    pred = _make(((2,), (1,)), ("id",))
    gold = _make(((1,), (2,)), ("id",))

    sql = "SELECT id FROM (SELECT id FROM users ORDER BY name) t"
    report = results_equivalent(pred, gold, gold_sql=sql)

    assert report.equivalent is True


@pytest.mark.fast
def test_order_by_at_top_level_after_cte_is_detected() -> None:
    pred = _make(((2,), (1,)), ("id",))
    gold = _make(((1,), (2,)), ("id",))

    sql = "WITH t AS (SELECT id FROM users) SELECT id FROM t ORDER BY id"
    report = results_equivalent(pred, gold, gold_sql=sql)

    assert report.equivalent is False


@pytest.mark.fast
def test_bytes_cells_compare_equal_when_identical() -> None:
    pred = _make(((b"abc",),), ("blob",))
    gold = _make(((b"abc",),), ("blob",))

    assert results_equivalent(pred, gold, gold_sql="SELECT blob FROM x").equivalent


@pytest.mark.fast
def test_bytes_cells_not_equivalent_when_different() -> None:
    pred = _make(((b"abc",),), ("blob",))
    gold = _make(((b"abd",),), ("blob",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT blob FROM x").equivalent


@pytest.mark.fast
def test_empty_gold_sql_treated_as_unordered() -> None:
    pred = _make(((2,), (1,)), ("id",))
    gold = _make(((1,), (2,)), ("id",))

    # Empty SQL is the degenerate case; the comparator must not crash and
    # must fall back to multiset semantics (no top-level ORDER BY).
    assert results_equivalent(pred, gold, gold_sql="").equivalent
