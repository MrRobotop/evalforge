"""Hypothesis properties for the three programmatic metrics.

Reflexivity is the load-bearing invariant: a metric that doesn't return
1.0 for ``metric(x, x)`` is broken in a way that silently breaks every
downstream comparison. We exercise it on arbitrary text for the syntactic
metrics (ESM, ComponentMatch) and on a curated list of valid SQL for EA
(which actually executes the queries).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evalforge.metrics.component import ComponentMatchMetric
from evalforge.metrics.exact_match import ExactSetMatchMetric
from evalforge.metrics.execution import ExecutionAccuracyMetric

_FIXTURE_DB = str(Path(__file__).resolve().parents[1] / "fixtures" / "tiny.sqlite")
_DB_UNUSED = "/unused"

_VALID_SQL_AGAINST_TINY = [
    "SELECT count(*) FROM users",
    "SELECT id FROM users WHERE id > 1",
    "SELECT id, name FROM users ORDER BY id",
    "SELECT count(*) FROM products WHERE price > 5",
    "SELECT u.id FROM users u JOIN orders o ON o.user_id = u.id",
]


@pytest.mark.fast
@settings(max_examples=200, deadline=None)
@given(sql=st.text(max_size=200))
def test_esm_reflexivity(sql: str) -> None:
    metric = ExactSetMatchMetric()
    assert metric(sql, sql, _DB_UNUSED).score == 1.0


@pytest.mark.fast
@settings(max_examples=200, deadline=None)
@given(sql=st.text(max_size=200))
def test_component_match_reflexivity(sql: str) -> None:
    metric = ComponentMatchMetric()
    assert metric(sql, sql, _DB_UNUSED).score == 1.0


@pytest.mark.fast
@settings(max_examples=200, deadline=None)
@given(a=st.text(max_size=100), b=st.text(max_size=100))
def test_esm_symmetry(a: str, b: str) -> None:
    metric = ExactSetMatchMetric()
    assert metric(a, b, _DB_UNUSED).score == metric(b, a, _DB_UNUSED).score


@pytest.mark.fast
@settings(max_examples=200, deadline=None)
@given(a=st.text(max_size=100), b=st.text(max_size=100))
def test_component_match_symmetry(a: str, b: str) -> None:
    metric = ComponentMatchMetric()
    assert metric(a, b, _DB_UNUSED).score == metric(b, a, _DB_UNUSED).score


@pytest.mark.fast
@pytest.mark.parametrize("sql", _VALID_SQL_AGAINST_TINY)
def test_ea_reflexivity_on_valid_sql(sql: str) -> None:
    metric = ExecutionAccuracyMetric()
    assert metric(sql, sql, _FIXTURE_DB).score == 1.0
