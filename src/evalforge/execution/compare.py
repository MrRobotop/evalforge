"""Result-equivalence comparator for SQL evaluation.

Equivalence relation
====================

Given two ``QueryResult`` values ``predicted`` and ``gold`` and the gold SQL
string used to produce ``gold``, the two results are *equivalent* iff ALL of
the following hold:

1. Both have ``error is None``. Errored results are never equivalent — even
   when both errored. The ``reason`` field surfaces both error strings.
2. The two ``columns`` tuples have the same length and matching names at
   each position (whitespace-stripped, case-sensitive).
3. The two row collections have the same length.
4. The row collections are equal under cell-equality:

   - If ``gold_sql`` contains a top-level ``ORDER BY`` (sqlparse-detected,
     ignoring subqueries and CTEs) the comparison is positional.
   - Otherwise the comparison is multiset-based: both sides are sorted by a
     canonical key and then compared positionally.

5. Cell equality:

   - ``None == None`` is equal.
   - Two ``bool`` values compare by identity. ``bool`` never equals ``int``.
   - Two non-bool numerics (``int``, ``float``, ``Decimal``) use
     ``math.isclose(rel_tol=float_rel_tol, abs_tol=float_abs_tol)``. NaN is
     never equal to anything, including itself.
   - Two ``str`` values use ``==`` (or ``casefold()`` if
     ``case_sensitive_strings`` is False).
   - Two ``bytes`` / ``date`` / ``datetime`` use ``==``.
   - Mismatched types are never equal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal

import sqlparse
from sqlparse.sql import Parenthesis, TokenList
from sqlparse.tokens import Keyword

from evalforge.execution.sandbox import QueryResult


@dataclass(frozen=True)
class EquivalenceReport:
    """Outcome of a result-set equivalence check.

    ``equivalent`` is the binary verdict; ``reason`` carries a short
    human-readable string when the verdict is False (e.g.
    ``"row count mismatch"``) so callers don't have to reproduce the
    comparison to explain a failure.
    """

    equivalent: bool
    reason: str | None = None


def _cells_equal(
    a: object,
    b: object,
    *,
    float_rel_tol: float,
    float_abs_tol: float,
    case_sensitive_strings: bool,
) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False

    a_is_bool = isinstance(a, bool)
    b_is_bool = isinstance(b, bool)
    if a_is_bool or b_is_bool:
        # bool only equals bool, never int.
        return a_is_bool and b_is_bool and a is b

    if isinstance(a, (int, float, Decimal)) and isinstance(b, (int, float, Decimal)):
        try:
            return math.isclose(float(a), float(b), rel_tol=float_rel_tol, abs_tol=float_abs_tol)
        except (TypeError, ValueError):
            return False

    if isinstance(a, str) and isinstance(b, str):
        if case_sensitive_strings:
            return a == b
        return a.casefold() == b.casefold()

    if type(a) is not type(b):
        return False

    return a == b


def _canonical_cell_key(v: object) -> tuple[str, object]:
    """Build a stable sort key for a cell.

    Floats are rounded to 9 decimals to reduce sort-order misalignment for
    values near 1.0 in the multiset comparison path. This is *not* a fully
    tolerance-aware key — for very large floats whose tolerance window
    exceeds 1e-9, two cells that are equal under ``math.isclose`` can still
    produce different keys. Spider/BIRD result sets are small integers and
    short strings in practice, so this approximation is acceptable; if a
    domain with large fuzzy floats is added later, this should be replaced
    with an O(n^2) tolerance-aware bag matcher.
    """
    if v is None:
        return ("null", "")
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, Decimal)) and not isinstance(v, bool):
        return ("num", float(v))
    if isinstance(v, float):
        return ("num", round(v, 9))
    if isinstance(v, str):
        return ("str", v)
    return (type(v).__name__, repr(v))


def _row_key(row: tuple[object, ...]) -> tuple[tuple[str, object], ...]:
    return tuple(_canonical_cell_key(c) for c in row)


def _has_top_level_order_by(sql: str) -> bool:
    """Return True iff ``sql`` contains an ``ORDER BY`` at its outermost level.

    "Top-level" means: not inside a parenthesized subquery, and not inside the
    body of a CTE. The body of a CTE is itself parenthesized in standard SQL,
    so the parenthesis filter handles both cases.
    """
    if not sql:
        return False

    statements = sqlparse.parse(sql)
    if not statements:
        return False
    statement = statements[0]

    def _walk_top_level(token_list: TokenList) -> bool:
        for tok in token_list.tokens:
            if isinstance(tok, Parenthesis):
                # Subqueries and CTE bodies are parenthesized; do not descend.
                continue
            if tok.ttype is Keyword and tok.normalized.upper() == "ORDER BY":
                return True
            if isinstance(tok, TokenList):
                if _walk_top_level(tok):
                    return True
        return False

    return _walk_top_level(statement)


def results_equivalent(
    predicted: QueryResult,
    gold: QueryResult,
    gold_sql: str,
    *,
    float_rel_tol: float = 1e-6,
    float_abs_tol: float = 1e-9,
    case_sensitive_strings: bool = True,
) -> EquivalenceReport:
    """Return an EquivalenceReport for ``predicted`` vs ``gold``."""
    if predicted.error is not None and gold.error is not None:
        return EquivalenceReport(
            equivalent=False,
            reason=f"both errored: predicted={predicted.error!r}; gold={gold.error!r}",
        )
    if predicted.error is not None:
        return EquivalenceReport(
            equivalent=False,
            reason=f"predicted errored: {predicted.error!r}",
        )
    if gold.error is not None:
        return EquivalenceReport(
            equivalent=False,
            reason=f"gold errored: {gold.error!r}",
        )

    if len(predicted.columns) != len(gold.columns):
        return EquivalenceReport(
            equivalent=False,
            reason=(f"column count differs: {len(predicted.columns)} vs {len(gold.columns)}"),
        )

    for i, (p, g) in enumerate(zip(predicted.columns, gold.columns, strict=True)):
        if p.strip() != g.strip():
            return EquivalenceReport(
                equivalent=False,
                reason=f"column[{i}] differs: {p!r} vs {g!r}",
            )

    if len(predicted.rows) != len(gold.rows):
        return EquivalenceReport(
            equivalent=False,
            reason=f"row count differs: {len(predicted.rows)} vs {len(gold.rows)}",
        )

    if _has_top_level_order_by(gold_sql):
        pred_rows = predicted.rows
        gold_rows = gold.rows
    else:
        pred_rows = tuple(sorted(predicted.rows, key=_row_key))
        gold_rows = tuple(sorted(gold.rows, key=_row_key))

    for row_idx, (pr, gr) in enumerate(zip(pred_rows, gold_rows, strict=True)):
        for col_idx, (pc, gc) in enumerate(zip(pr, gr, strict=True)):
            if not _cells_equal(
                pc,
                gc,
                float_rel_tol=float_rel_tol,
                float_abs_tol=float_abs_tol,
                case_sensitive_strings=case_sensitive_strings,
            ):
                return EquivalenceReport(
                    equivalent=False,
                    reason=f"row[{row_idx}].col[{col_idx}] differs: {pc!r} vs {gc!r}",
                )
    return EquivalenceReport(equivalent=True)
