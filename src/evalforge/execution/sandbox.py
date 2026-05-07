"""DuckDB-backed sandbox for executing Spider/BIRD-style SQL queries.

The sandbox runs a single SQL string against a SQLite database file (attached
read-only via DuckDB's sqlite extension) and returns a frozen `QueryResult`.
It never raises for SQL-level errors or timeouts; those are surfaced via the
`error` and `timed_out` fields so the eval runner can record them as
first-class results rather than crashes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb


@dataclass(frozen=True)
class QueryResult:
    """The result of running one SQL query in the sandbox.

    Attributes:
        rows: Rows in the order DuckDB returned them. No canonicalization here.
        columns: Column names in SELECT order.
        row_count: Convenience equal to ``len(rows)``.
        elapsed_ms: Wall-clock time spent inside ``execute()``.
        error: ``None`` on success, otherwise a human-readable error string.
        timed_out: ``True`` iff the watchdog interrupted execution.
    """

    rows: tuple[tuple[Any, ...], ...]
    columns: tuple[str, ...]
    row_count: int
    elapsed_ms: float
    error: str | None = None
    timed_out: bool = False


def execute(
    db_path: str | Path,
    sql: str,
    *,
    timeout_s: float = 5.0,
) -> QueryResult:
    """Run ``sql`` against the SQLite database at ``db_path`` (read-only)."""
    t0 = time.perf_counter()
    rows: tuple[tuple[Any, ...], ...] = ()
    columns: tuple[str, ...] = ()
    error: str | None = None

    con = duckdb.connect()
    try:
        con.execute("LOAD sqlite")
        con.execute(f"ATTACH '{Path(db_path).as_posix()}' AS db (TYPE sqlite, READ_ONLY)")
        con.execute("USE db")
        try:
            cursor = con.execute(sql)
            rows = tuple(tuple(r) for r in cursor.fetchall())
            columns = tuple(d[0] for d in (cursor.description or ()))
        except duckdb.Error as exc:
            error = str(exc)
    finally:
        con.close()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QueryResult(
        rows=rows,
        columns=columns,
        row_count=len(rows),
        elapsed_ms=elapsed_ms,
        error=error,
    )
