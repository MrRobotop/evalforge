"""Component-level matching — per-clause F1, useful for diagnosis.

The metric extracts each top-level clause (SELECT, WHERE, GROUP BY,
HAVING, ORDER BY), tokenizes it (paren-aware), and computes a set-based
F1 between the predicted and gold token sets. The reported score is the
mean per-clause F1, restricted to clauses that appear in *at least one*
side — vacuous matches (a clause absent in both) don't inflate the
score.

This metric is **diagnostic, not summary**: don't ship a single
"component-F1 = 0.78" number as the eval headline. Use it to surface
which *kind* of clause a model struggles with — e.g. "WHERE-clause F1
of 0.62 suggests the model loses fidelity on filter conditions."

Token splitting:

- SELECT / GROUP BY / ORDER BY: top-level comma-separated, paren-aware.
- WHERE / HAVING: top-level ``AND``-separated, paren-aware. (``OR`` is
  rare in Spider/BIRD; if needed, add it later — flagged in
  METHODOLOGY.md as a known limitation.)

Token canonicalization is lowercase + whitespace-collapsed, no aliasing
or further normalization. The metric is intentionally syntactic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from evalforge.metrics.base import MetricResult

_TRACKED_CLAUSES: tuple[str, ...] = (
    "select",
    "where",
    "group by",
    "having",
    "order by",
)
_ALL_KEYWORDS: tuple[str, ...] = (
    "select",
    "from",
    "where",
    "group by",
    "having",
    "order by",
    "limit",
)
_WHITESPACE = re.compile(r"\s+")


def _paren_depth_at(s: str, idx: int) -> int:
    return s.count("(", 0, idx) - s.count(")", 0, idx)


def _split_top_level(s: str, sep_pattern: re.Pattern[str]) -> list[str]:
    """Split ``s`` on ``sep_pattern`` at parenthesis depth 0."""
    parts: list[str] = []
    last = 0
    for m in sep_pattern.finditer(s):
        if _paren_depth_at(s, m.start()) == 0:
            parts.append(s[last : m.start()].strip())
            last = m.end()
    parts.append(s[last:].strip())
    return [p for p in parts if p]


_COMMA = re.compile(r",")
_AND = re.compile(r"\s+and\s+", re.IGNORECASE)


def _tokenize(clause_name: str, body: str) -> list[str]:
    if clause_name in ("select", "group by", "order by"):
        return _split_top_level(body, _COMMA)
    if clause_name in ("where", "having"):
        return _split_top_level(body, _AND)
    return [body]


def _extract_clauses(sql: str) -> dict[str, list[str]]:
    """Map clause name → list of canonicalized token strings."""
    canon = sql.lower().rstrip(";").strip()
    canon = _WHITESPACE.sub(" ", canon)

    # Locate each tracked top-level keyword (skip those inside parens).
    spans: list[tuple[int, int, str]] = []
    for kw in _ALL_KEYWORDS:
        pattern = re.compile(rf"\b{re.escape(kw)}\b")
        for m in pattern.finditer(canon):
            if _paren_depth_at(canon, m.start()) == 0:
                spans.append((m.start(), m.end(), kw))
    spans.sort()

    clauses: dict[str, list[str]] = {}
    for i, (_start, end, kw) in enumerate(spans):
        next_start = spans[i + 1][0] if i + 1 < len(spans) else len(canon)
        body = canon[end:next_start].strip()
        if not body:
            continue
        if kw not in _TRACKED_CLAUSES:
            continue
        clauses[kw] = _tokenize(kw, body)
    return clauses


def _set_f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    intersection = pred_set & gold_set
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


class ComponentMatchMetric:
    """Mean per-clause F1; diagnostic, not headline."""

    name = "component_match"

    def __call__(
        self,
        prediction: str,
        gold: str,
        ctx: Mapping[str, Any],
    ) -> MetricResult:
        """Return mean per-clause F1 with the per-clause breakdown in ``details``."""
        pred_clauses = _extract_clauses(prediction)
        gold_clauses = _extract_clauses(gold)

        per_clause: dict[str, float] = {}
        for clause in _TRACKED_CLAUSES:
            p_tokens = pred_clauses.get(clause, [])
            g_tokens = gold_clauses.get(clause, [])
            if not p_tokens and not g_tokens:
                # Vacuous: clause absent on both sides; exclude from mean.
                continue
            per_clause[clause] = _set_f1(p_tokens, g_tokens)

        score = sum(per_clause.values()) / len(per_clause) if per_clause else 1.0
        return MetricResult(
            score=score,
            details={
                "per_clause_f1": per_clause,
                "predicted_clauses": pred_clauses,
                "gold_clauses": gold_clauses,
            },
        )
