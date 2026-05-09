"""Exact Set Match (ESM) — Spider's original syntactic metric.

ESM scores 1.0 iff the two SQL strings are identical after a fixed
canonicalization pass:

1. Strip ``--`` and ``/* ... */`` comments.
2. Strip trailing semicolons and surrounding whitespace.
3. Lowercase.
4. Collapse runs of whitespace to a single space.
5. Strip ``AS <alias>`` clauses (the explicit alias form only).
6. Sort the top-level SELECT projection list (parenthesis-aware split).

ESM is deliberately a floor metric: it rewards models that produce
syntactically-similar SQL and penalizes equivalent SQL written in a
different style. Use Execution Accuracy for the headline number; use
the EA-vs-ESM gap to reason about *fluency vs. fidelity* (a model with
EA == ESM produces SQL that's both correct and conventional; a model
with EA >> ESM produces unconventional but correct SQL; a model with
EA == ESM == 0 produces SQL that's neither).

Documented limitations of this canonicalization:

- Implicit table aliases (``FROM users u``) are not normalized.
- Subquery SELECT projections are not sorted.
- Operator-equivalent expressions (``x BETWEEN 1 AND 3`` vs.
  ``x >= 1 AND x <= 3``) are syntactically different and score 0.

These are EA's job, not ESM's.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from evalforge.metrics.base import MetricResult

_COMMENT_LINE = re.compile(r"--[^\n]*")
_COMMENT_BLOCK = re.compile(r"/\*.*?\*/", re.DOTALL)
_WHITESPACE = re.compile(r"\s+")
_AS_ALIAS = re.compile(r"\s+as\s+[a-z_][a-z0-9_]*")
_TOP_SELECT = re.compile(r"^select\s+(.+?)\s+from\s", re.DOTALL)


def _split_top_level_commas(s: str) -> list[str]:
    """Split on commas at paren-depth 0."""
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    tail = s[start:].strip()
    if tail or parts:
        parts.append(tail)
    return parts


def _canonicalize(sql: str) -> str:
    sql = _COMMENT_LINE.sub("", sql)
    sql = _COMMENT_BLOCK.sub("", sql)
    sql = sql.strip().rstrip(";").strip()
    sql = sql.lower()
    sql = _WHITESPACE.sub(" ", sql)
    sql = _AS_ALIAS.sub("", sql)

    m = _TOP_SELECT.match(sql)
    if m is not None:
        projections = _split_top_level_commas(m.group(1))
        projections.sort()
        # Not a SQL injection vector: this string is never executed; it is
        # only compared against another canonicalized string.
        sql = f"select {', '.join(projections)} from " + sql[m.end() :]  # noqa: S608

    return sql.strip()


class ExactSetMatchMetric:
    """Binary syntactic-equivalence metric after canonicalization."""

    name = "exact_set_match"

    def __call__(
        self,
        prediction: str,
        gold: str,
        ctx: Mapping[str, Any],
    ) -> MetricResult:
        """Return 1.0 iff canonical-form predicted SQL equals canonical-form gold."""
        pred_canon = _canonicalize(prediction)
        gold_canon = _canonicalize(gold)
        equal = pred_canon == gold_canon
        return MetricResult(
            score=1.0 if equal else 0.0,
            details={
                "predicted_canonical": pred_canon,
                "gold_canonical": gold_canon,
            },
        )
