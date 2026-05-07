"""Execution layer: deterministic SQL sandbox and result-equivalence comparator."""

from evalforge.execution.compare import EquivalenceReport, results_equivalent
from evalforge.execution.sandbox import QueryResult, execute

__all__ = [
    "EquivalenceReport",
    "QueryResult",
    "execute",
    "results_equivalent",
]
