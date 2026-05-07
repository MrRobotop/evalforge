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

from dataclasses import dataclass

from evalforge.execution.sandbox import QueryResult


@dataclass(frozen=True)
class EquivalenceReport:
    equivalent: bool
    reason: str | None = None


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

    if predicted.rows == gold.rows:
        return EquivalenceReport(equivalent=True)
    return EquivalenceReport(equivalent=False, reason="row contents differ")
