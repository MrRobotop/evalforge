"""Hypothesis-driven properties for the result-equivalence comparator."""

from __future__ import annotations

import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evalforge.execution.compare import results_equivalent
from evalforge.execution.sandbox import QueryResult

# Stable scalars — exclude NaN/Infinity (NaN is intentionally never equal to
# itself in our cell rules), exclude bool (we treat bool != int strictly,
# which would create asymmetries when types are randomized cell-by-cell).
_cells = st.one_of(
    st.none(),
    st.integers(min_value=-(2**31), max_value=2**31),
    st.floats(allow_nan=False, allow_infinity=False, width=64),
    st.text(max_size=20),
)


@st.composite
def _query_results(draw: st.DrawFn) -> QueryResult:
    n_cols = draw(st.integers(min_value=1, max_value=4))
    columns = tuple(f"c{i}" for i in range(n_cols))
    rows = draw(
        st.lists(
            st.tuples(*[_cells for _ in range(n_cols)]),
            min_size=0,
            max_size=8,
        )
    )
    return QueryResult(
        rows=tuple(rows),
        columns=columns,
        row_count=len(rows),
        elapsed_ms=1.0,
    )


@pytest.mark.fast
@settings(max_examples=200, deadline=None)
@given(qr=_query_results())
def test_reflexivity(qr: QueryResult) -> None:
    assert results_equivalent(qr, qr, gold_sql="SELECT 1").equivalent


@pytest.mark.fast
@settings(max_examples=200, deadline=None)
@given(a=_query_results(), b=_query_results())
def test_symmetry(a: QueryResult, b: QueryResult) -> None:
    forward = results_equivalent(a, b, gold_sql="SELECT 1").equivalent
    backward = results_equivalent(b, a, gold_sql="SELECT 1").equivalent
    assert forward == backward


@pytest.mark.fast
@settings(max_examples=200, deadline=None)
@given(qr=_query_results(), seed=st.integers(min_value=0, max_value=10**6))
def test_multiset_invariance_under_row_shuffle_when_no_order_by(qr: QueryResult, seed: int) -> None:
    rng = random.Random(seed)
    shuffled = list(qr.rows)
    rng.shuffle(shuffled)
    qr_shuffled = QueryResult(
        rows=tuple(shuffled),
        columns=qr.columns,
        row_count=qr.row_count,
        elapsed_ms=qr.elapsed_ms,
    )
    assert results_equivalent(qr, qr_shuffled, gold_sql="SELECT 1").equivalent
