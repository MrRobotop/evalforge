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
    """Run ``sql`` against the SQLite database at ``db_path`` (read-only).

    Execution happens on a worker thread; a ``threading.Timer`` arms
    ``connection.interrupt()`` after ``timeout_s`` seconds, which causes
    DuckDB to abort the query and raise ``duckdb.InterruptException``.
    """
    import concurrent.futures
    import threading

    t0 = time.perf_counter()
    rows: tuple[tuple[Any, ...], ...] = ()
    columns: tuple[str, ...] = ()
    error: str | None = None
    timed_out = False

    con = duckdb.connect()
    try:
        con.execute("LOAD sqlite")
        con.execute(f"ATTACH '{Path(db_path).as_posix()}' AS db (TYPE sqlite, READ_ONLY)")
        con.execute("USE db")

        def _run() -> tuple[tuple[tuple[Any, ...], ...], tuple[str, ...]]:
            cursor = con.execute(sql)
            fetched = tuple(tuple(r) for r in cursor.fetchall())
            cols = tuple(d[0] for d in (cursor.description or ()))
            return fetched, cols

        watchdog = threading.Timer(timeout_s, con.interrupt)
        watchdog.daemon = True
        watchdog.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_run)
                try:
                    rows, columns = future.result(timeout=timeout_s + 1.0)
                except concurrent.futures.TimeoutError:
                    # Watchdog should have fired already; this is a belt-and-suspenders fallback.
                    con.interrupt()
                    timed_out = True
                    error = "timeout"
        finally:
            watchdog.cancel()

    except duckdb.InterruptException:
        timed_out = True
        error = "timeout"
    except duckdb.Error as exc:
        error = str(exc)
    finally:
        # An inner future.result() may have re-raised duckdb errors.
        try:
            con.close()
        except duckdb.Error:
            pass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QueryResult(
        rows=rows,
        columns=columns,
        row_count=len(rows),
        elapsed_ms=elapsed_ms,
        error=error,
        timed_out=timed_out,
    )
