"""Execution layer: deterministic SQL sandbox and result-equivalence comparator."""

from evalforge.execution.sandbox import QueryResult, execute

__all__ = ["QueryResult", "execute"]
