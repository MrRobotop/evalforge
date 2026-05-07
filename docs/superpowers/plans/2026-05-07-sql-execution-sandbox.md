# SQL Execution Sandbox & Result Comparator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic, safe SQL executor (`sandbox.py`) that runs Spider/BIRD-style SQLite queries via DuckDB, plus a result-equivalence comparator (`compare.py`) with documented semantics that downstream metrics can rely on.

**Architecture:** Two pure modules. `sandbox.py` does *only* execution: open a fresh DuckDB connection per call, attach the SQLite DB read-only, run the SQL on a worker thread with a watchdog `Timer` that calls `connection.interrupt()` on timeout, return a frozen `QueryResult`. `compare.py` does *only* equivalence: takes two `QueryResult`s plus the gold SQL string, and returns an `EquivalenceReport(equivalent, reason)`. ORDER-BY-awareness uses `sqlparse` to detect a top-level `ORDER BY` (ignoring subqueries/CTEs).

**Tech Stack:** Python 3.11+, DuckDB 1.0+ (with bundled SQLite extension), sqlparse 0.5+, pytest, hypothesis, ruff, uv.

**Reference spec:** `docs/superpowers/specs/2026-05-07-sql-execution-sandbox-design.md`.

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `pyproject.toml` | modify | Add `sqlparse>=0.5` to runtime deps |
| `src/evalforge/execution/__init__.py` | modify | Re-export `QueryResult`, `execute`, `EquivalenceReport`, `results_equivalent` |
| `src/evalforge/execution/sandbox.py` | create | `QueryResult` dataclass + `execute(db_path, sql, *, timeout_s)` |
| `src/evalforge/execution/compare.py` | create | `EquivalenceReport` + `results_equivalent(...)` + module-level docstring documenting the equivalence relation |
| `tests/unit/execution/__init__.py` | create | Make `tests/unit/execution` a package |
| `tests/unit/execution/test_sandbox.py` | create | Sandbox unit tests (uses tmp SQLite) |
| `tests/unit/execution/test_compare.py` | create | Comparator unit tests (no DB; hand-built `QueryResult`s) |
| `tests/property/test_compare_properties.py` | create | Hypothesis-driven properties: reflexivity, symmetry, multiset invariance |
| `CHANGELOG.md` | modify | Append phase entry |

Build order: dependencies & scaffolding → executor → comparator → property tests → polish. Comparator tests live entirely in-memory with hand-built `QueryResult`s, so they don't depend on the executor running correctly.

---

## Task 1: Add `sqlparse` dependency, pre-warm DuckDB SQLite extension, and create test package

**Files:**
- Modify: `pyproject.toml` (dependencies list)
- Create: `tests/unit/execution/__init__.py` (empty package marker)

- [ ] **Step 1: Add `sqlparse>=0.5` to runtime dependencies**

In `pyproject.toml`, locate the `dependencies = [ ... ]` block and add `"sqlparse>=0.5"` immediately after the `"diskcache>=5.6"` line (keeping alphabetical order is not required by the project, but inserting late minimizes diff churn).

- [ ] **Step 2: Sync the environment**

Run: `uv sync`
Expected: resolves and installs `sqlparse` plus its (zero) deps; existing packages unchanged. No errors.

- [ ] **Step 3: Pre-warm DuckDB's SQLite extension cache (one-time, offline-safe afterwards)**

Run: `uv run python -c "import duckdb; duckdb.connect().execute('INSTALL sqlite; LOAD sqlite;')"`
Expected: no output, no error. The extension is cached at `~/.duckdb/extensions/...`. Subsequent `LOAD sqlite` calls work offline.

If this fails with a network error, retry on a connected machine; the binary cache is portable.

- [ ] **Step 4: Create the unit-execution test package marker**

Create `tests/unit/execution/__init__.py` with content:
```python
```
(Empty file. The empty file is intentional — it makes pytest treat the directory as a package, so test IDs render predictably.)

- [ ] **Step 5: Verify baseline still green**

Run: `uv run pytest -m fast -q`
Expected: `1 passed` (the existing smoke test).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock tests/unit/execution/__init__.py
git commit -m "chore: add sqlparse dep and execution test package"
```

---

## Task 2: Define `QueryResult` and a minimal `execute()` happy path against an attached SQLite

**Files:**
- Create: `src/evalforge/execution/sandbox.py`
- Create: `tests/unit/execution/test_sandbox.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/execution/test_sandbox.py`:

```python
"""Unit tests for the SQL execution sandbox."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from evalforge.execution.sandbox import QueryResult, execute


@pytest.fixture
def tiny_db(tmp_path: Path) -> Path:
    """Build a tiny SQLite DB with a single `users` table for sandbox tests."""
    db_path = tmp_path / "tiny.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        INSERT INTO users (id, name, age) VALUES (1, 'Ada', 36), (2, 'Bo', 41), (3, 'Cy', 22);
        """
    )
    conn.commit()
    conn.close()
    return db_path


@pytest.mark.fast
def test_select_returns_rows_columns_and_metadata(tiny_db: Path) -> None:
    result = execute(tiny_db, "SELECT id, name FROM users ORDER BY id")

    assert isinstance(result, QueryResult)
    assert result.error is None
    assert result.timed_out is False
    assert result.columns == ("id", "name")
    assert result.rows == ((1, "Ada"), (2, "Bo"), (3, "Cy"))
    assert result.row_count == 3
    assert result.elapsed_ms > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/execution/test_sandbox.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.execution.sandbox'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/evalforge/execution/sandbox.py`:

```python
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
    timeout_s: float = 5.0,  # noqa: ARG001 - timeout wired in a later task
) -> QueryResult:
    """Run ``sql`` against the SQLite database at ``db_path`` (read-only)."""
    t0 = time.perf_counter()
    con = duckdb.connect()
    try:
        con.execute("LOAD sqlite")
        con.execute(f"ATTACH '{Path(db_path).as_posix()}' AS db (TYPE sqlite, READ_ONLY)")
        con.execute("USE db")
        cursor = con.execute(sql)
        rows = tuple(tuple(r) for r in cursor.fetchall())
        columns = tuple(d[0] for d in (cursor.description or ()))
    finally:
        con.close()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return QueryResult(
        rows=rows,
        columns=columns,
        row_count=len(rows),
        elapsed_ms=elapsed_ms,
    )
```

(Note: the SQL injection of `db_path` here is acceptable because the path comes from trusted internal config — Spider/BIRD dataset roots — never from user input. The next task adds error handling and a later task adds the timeout. The `noqa: ARG001` will be removed when the timeout is wired in Task 4.)

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/unit/execution/test_sandbox.py -q`
Expected: `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/sandbox.py tests/unit/execution/test_sandbox.py
git commit -m "feat(execution): add QueryResult and minimal execute() against attached SQLite"
```

---

## Task 3: Sandbox error handling — malformed SQL and write attempts

**Files:**
- Modify: `src/evalforge/execution/sandbox.py`
- Modify: `tests/unit/execution/test_sandbox.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/unit/execution/test_sandbox.py`:

```python
@pytest.mark.fast
def test_malformed_sql_returns_error_not_exception(tiny_db: Path) -> None:
    result = execute(tiny_db, "SLECT id FROM users")  # typo: SLECT

    assert result.error is not None
    assert result.timed_out is False
    assert result.rows == ()
    assert result.columns == ()
    assert result.row_count == 0
    assert result.elapsed_ms >= 0


@pytest.mark.fast
def test_write_attempt_against_readonly_attach_returns_error(tiny_db: Path) -> None:
    result = execute(tiny_db, "INSERT INTO users (id, name, age) VALUES (99, 'X', 99)")

    assert result.error is not None
    assert result.timed_out is False
    # The exact phrasing depends on DuckDB version; we just assert the
    # result reports an error and produces no rows.
    assert result.rows == ()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/unit/execution/test_sandbox.py -q`
Expected: 2 failures with `duckdb.Error` (or subclass) bubbling out of `execute()`.

- [ ] **Step 3: Wrap execution in a try/except returning an errored `QueryResult`**

In `src/evalforge/execution/sandbox.py`, replace the body of `execute()` with:

```python
def execute(
    db_path: str | Path,
    sql: str,
    *,
    timeout_s: float = 5.0,  # noqa: ARG001 - timeout wired in a later task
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/unit/execution/test_sandbox.py -q`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/sandbox.py tests/unit/execution/test_sandbox.py
git commit -m "feat(execution): catch duckdb.Error and surface as QueryResult.error"
```

---

## Task 4: Sandbox timeout via worker thread + `connection.interrupt()` watchdog

**Files:**
- Modify: `src/evalforge/execution/sandbox.py`
- Modify: `tests/unit/execution/test_sandbox.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/unit/execution/test_sandbox.py`:

```python
@pytest.mark.fast
def test_long_running_query_is_interrupted_on_timeout(tiny_db: Path) -> None:
    # range(10**10) is intentionally large so the query cannot finish before
    # the watchdog fires. The exact runtime without an interrupt is several
    # seconds; with timeout_s=0.05 the test should complete in < 1s.
    sql = "SELECT count(*) FROM range(0, 10000000000)"
    t0 = time.perf_counter()
    result = execute(tiny_db, sql, timeout_s=0.05)
    elapsed_s = time.perf_counter() - t0

    assert result.timed_out is True
    assert result.error == "timeout"
    assert result.rows == ()
    # Generous upper bound: the watchdog should fire well within 1s.
    assert elapsed_s < 1.0
```

Also add `import time` at the top of the file if it isn't already imported (it is not, in the current draft).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/unit/execution/test_sandbox.py::test_long_running_query_is_interrupted_on_timeout -q`
Expected: FAIL — either the test hangs (kill with Ctrl-C and proceed) or asserts `timed_out is False`.

- [ ] **Step 3: Implement the watchdog**

Replace the body of `execute()` in `src/evalforge/execution/sandbox.py` with:

```python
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
```

Also: at the top of the file, replace the existing `import time` (if present) — and ensure `import duckdb` and `from pathlib import Path` remain imported. Move the inner `_run` and watchdog setup into the function body as shown.

The previous note said `noqa: ARG001` on `timeout_s`; remove that suppression, since `timeout_s` is now used.

Note that `future.result()` re-raises the worker's exception, so `duckdb.InterruptException` (raised on the worker thread when `interrupt()` fires mid-query) propagates out and is caught by the outer `except`.

- [ ] **Step 4: Run all sandbox tests**

Run: `uv run pytest tests/unit/execution/test_sandbox.py -q`
Expected: `4 passed`. The timeout test should complete in well under 1s.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/sandbox.py tests/unit/execution/test_sandbox.py
git commit -m "feat(execution): add per-query timeout via interrupt() watchdog"
```

---

## Task 5: Re-export sandbox API from `execution.__init__`

**Files:**
- Modify: `src/evalforge/execution/__init__.py`

- [ ] **Step 1: Replace the package init with explicit re-exports**

Open `src/evalforge/execution/__init__.py` and replace the contents with:

```python
"""Execution layer: deterministic SQL sandbox and result-equivalence comparator."""

from evalforge.execution.sandbox import QueryResult, execute

__all__ = ["QueryResult", "execute"]
```

- [ ] **Step 2: Verify imports still resolve**

Run: `uv run python -c "from evalforge.execution import QueryResult, execute; print('ok')"`
Expected: prints `ok`.

Run: `uv run pytest -m fast -q`
Expected: `5 passed` (1 smoke + 4 sandbox).

- [ ] **Step 3: Commit**

```bash
git add src/evalforge/execution/__init__.py
git commit -m "feat(execution): re-export QueryResult and execute from package init"
```

---

## Task 6: Comparator skeleton — `EquivalenceReport` + identical-results case

**Files:**
- Create: `src/evalforge/execution/compare.py`
- Create: `tests/unit/execution/test_compare.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/execution/test_compare.py`:

```python
"""Unit tests for the result-equivalence comparator."""

from __future__ import annotations

import pytest

from evalforge.execution.compare import EquivalenceReport, results_equivalent
from evalforge.execution.sandbox import QueryResult


def _make(
    rows: tuple[tuple[object, ...], ...] = (),
    columns: tuple[str, ...] = (),
    *,
    error: str | None = None,
) -> QueryResult:
    return QueryResult(
        rows=rows,
        columns=columns,
        row_count=len(rows),
        elapsed_ms=1.0,
        error=error,
    )


@pytest.mark.fast
def test_identical_results_are_equivalent() -> None:
    pred = _make(((1, "Ada"), (2, "Bo")), ("id", "name"))
    gold = _make(((1, "Ada"), (2, "Bo")), ("id", "name"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, name FROM users ORDER BY id")

    assert isinstance(report, EquivalenceReport)
    assert report.equivalent is True
    assert report.reason is None
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.execution.compare'`.

- [ ] **Step 3: Write minimal implementation**

Create `src/evalforge/execution/compare.py`:

```python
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
    gold_sql: str,  # noqa: ARG001 - used in a later task for ORDER BY detection
    *,
    float_rel_tol: float = 1e-6,  # noqa: ARG001 - used in a later task
    float_abs_tol: float = 1e-9,  # noqa: ARG001 - used in a later task
    case_sensitive_strings: bool = True,  # noqa: ARG001 - used in a later task
) -> EquivalenceReport:
    """Return an EquivalenceReport for ``predicted`` vs ``gold``."""
    if predicted == gold and predicted.error is None:
        return EquivalenceReport(equivalent=True)
    return EquivalenceReport(equivalent=False, reason="not yet implemented")
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: `1 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/compare.py tests/unit/execution/test_compare.py
git commit -m "feat(execution): add EquivalenceReport and identical-result comparator path"
```

---

## Task 7: Comparator — errored-side handling

**Files:**
- Modify: `src/evalforge/execution/compare.py`
- Modify: `tests/unit/execution/test_compare.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/execution/test_compare.py`:

```python
@pytest.mark.fast
def test_predicted_errored_is_not_equivalent() -> None:
    pred = _make(error="syntax: SLECT")
    gold = _make(((1,),), ("id",))

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is False
    assert report.reason is not None
    assert "predicted errored" in report.reason
    assert "syntax: SLECT" in report.reason


@pytest.mark.fast
def test_gold_errored_is_not_equivalent() -> None:
    pred = _make(((1,),), ("id",))
    gold = _make(error="boom")

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is False
    assert "gold errored" in (report.reason or "")
    assert "boom" in (report.reason or "")


@pytest.mark.fast
def test_both_errored_is_not_equivalent_and_reason_carries_both() -> None:
    pred = _make(error="bad pred")
    gold = _make(error="bad gold")

    report = results_equivalent(pred, gold, gold_sql="SELECT 1")

    assert report.equivalent is False
    assert "both errored" in (report.reason or "")
    assert "bad pred" in (report.reason or "")
    assert "bad gold" in (report.reason or "")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: 3 failures (the new tests; existing identical-case test still passes).

- [ ] **Step 3: Add error short-circuit to the comparator**

In `src/evalforge/execution/compare.py`, replace the body of `results_equivalent()` with:

```python
def results_equivalent(
    predicted: QueryResult,
    gold: QueryResult,
    gold_sql: str,  # noqa: ARG001 - used in a later task for ORDER BY detection
    *,
    float_rel_tol: float = 1e-6,  # noqa: ARG001 - used in a later task
    float_abs_tol: float = 1e-9,  # noqa: ARG001 - used in a later task
    case_sensitive_strings: bool = True,  # noqa: ARG001 - used in a later task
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

    if predicted == gold:
        return EquivalenceReport(equivalent=True)
    return EquivalenceReport(equivalent=False, reason="not yet implemented")
```

- [ ] **Step 4: Run all comparator tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/compare.py tests/unit/execution/test_compare.py
git commit -m "feat(execution): error-aware comparator short-circuits"
```

---

## Task 8: Comparator — column count, column names, row count

**Files:**
- Modify: `src/evalforge/execution/compare.py`
- Modify: `tests/unit/execution/test_compare.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/execution/test_compare.py`:

```python
@pytest.mark.fast
def test_different_column_count_not_equivalent() -> None:
    pred = _make(((1, "Ada", 36),), ("id", "name", "age"))
    gold = _make(((1, "Ada"),), ("id", "name"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, name FROM users")

    assert report.equivalent is False
    assert "column count" in (report.reason or "")


@pytest.mark.fast
def test_different_column_names_not_equivalent_and_reason_names_index() -> None:
    pred = _make(((1, 36),), ("id", "mean"))
    gold = _make(((1, 36),), ("id", "avg"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, avg FROM ...")

    assert report.equivalent is False
    reason = report.reason or ""
    assert "column[1]" in reason
    assert "'mean'" in reason and "'avg'" in reason


@pytest.mark.fast
def test_column_names_compare_after_whitespace_strip() -> None:
    pred = _make(((1,),), ("id",))
    gold = _make(((1,),), ("id ",))  # trailing space

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is True


@pytest.mark.fast
def test_different_row_count_not_equivalent() -> None:
    pred = _make(((1,), (2,)), ("id",))
    gold = _make(((1,),), ("id",))

    report = results_equivalent(pred, gold, gold_sql="SELECT id FROM users")

    assert report.equivalent is False
    assert "row count" in (report.reason or "")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: 4 failures.

- [ ] **Step 3: Add structural checks to the comparator**

In `src/evalforge/execution/compare.py`, expand `results_equivalent()` so that after the error short-circuit, the function performs column-count, column-name, and row-count checks before falling through to the placeholder:

```python
    # ... error short-circuits unchanged ...

    if len(predicted.columns) != len(gold.columns):
        return EquivalenceReport(
            equivalent=False,
            reason=(
                f"column count differs: {len(predicted.columns)} vs {len(gold.columns)}"
            ),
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
```

(The whitespace-stripped column comparison handles the case where DuckDB returns alias names with trailing spaces.)

- [ ] **Step 4: Run all comparator tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: `8 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/compare.py tests/unit/execution/test_compare.py
git commit -m "feat(execution): comparator validates column count, names, and row count"
```

---

## Task 9: Comparator — cell equality (None, bool, numerics with tolerance)

**Files:**
- Modify: `src/evalforge/execution/compare.py`
- Modify: `tests/unit/execution/test_compare.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/execution/test_compare.py`:

```python
import math


@pytest.mark.fast
def test_none_equals_none_in_cells() -> None:
    pred = _make(((1, None),), ("id", "name"))
    gold = _make(((1, None),), ("id", "name"))

    assert results_equivalent(pred, gold, gold_sql="SELECT id, name FROM x").equivalent


@pytest.mark.fast
def test_none_vs_zero_not_equivalent() -> None:
    pred = _make(((None,),), ("v",))
    gold = _make(((0,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_floats_within_default_rel_tol_equivalent() -> None:
    pred = _make(((1.0000001,),), ("v",))
    gold = _make(((1.0,),), ("v",))

    assert results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_floats_outside_rel_tol_not_equivalent() -> None:
    pred = _make(((1.01,),), ("v",))
    gold = _make(((1.0,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_nan_never_equal_to_nan() -> None:
    nan = float("nan")
    pred = _make(((nan,),), ("v",))
    gold = _make(((nan,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_bool_true_does_not_equal_int_one() -> None:
    pred = _make(((True,),), ("v",))
    gold = _make(((1,),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent


@pytest.mark.fast
def test_bool_true_equals_bool_true() -> None:
    pred = _make(((True,),), ("v",))
    gold = _make(((True,),), ("v",))

    assert results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: at least the float-tolerance and bool/int tests fail; the rest may pass on the strict tuple equality already in the comparator. Read the failure list — we'll fix all of them with one cell-equality function.

- [ ] **Step 3: Add `_cells_equal` and a row-by-row comparison**

In `src/evalforge/execution/compare.py`, after the `EquivalenceReport` dataclass, add a helper:

```python
import math
from decimal import Decimal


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
            return math.isclose(
                float(a), float(b), rel_tol=float_rel_tol, abs_tol=float_abs_tol
            )
        except (TypeError, ValueError):
            return False

    if isinstance(a, str) and isinstance(b, str):
        if case_sensitive_strings:
            return a == b
        return a.casefold() == b.casefold()

    if type(a) is not type(b):
        return False

    return a == b
```

Then replace the row comparison block at the end of `results_equivalent()` with:

```python
    for row_idx, (pr, gr) in enumerate(zip(predicted.rows, gold.rows, strict=True)):
        if len(pr) != len(gr):
            return EquivalenceReport(
                equivalent=False,
                reason=f"row[{row_idx}] cell count differs: {len(pr)} vs {len(gr)}",
            )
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
```

Now remove the `# noqa: ARG001` on `float_rel_tol`, `float_abs_tol`, and `case_sensitive_strings` — they're being used.

- [ ] **Step 4: Run all comparator tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: `15 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/compare.py tests/unit/execution/test_compare.py
git commit -m "feat(execution): per-cell equality with NULL/bool/numeric-tolerance rules"
```

---

## Task 10: Comparator — strings (case toggle) and type-mismatch rules

**Files:**
- Modify: `tests/unit/execution/test_compare.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/execution/test_compare.py`:

```python
@pytest.mark.fast
def test_strings_case_sensitive_by_default() -> None:
    pred = _make((("Ada",),), ("name",))
    gold = _make((("ada",),), ("name",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT name FROM x").equivalent


@pytest.mark.fast
def test_strings_case_insensitive_when_flag_off() -> None:
    pred = _make((("Ada",),), ("name",))
    gold = _make((("ada",),), ("name",))

    report = results_equivalent(
        pred, gold, gold_sql="SELECT name FROM x", case_sensitive_strings=False
    )
    assert report.equivalent is True


@pytest.mark.fast
def test_int_one_does_not_equal_string_one() -> None:
    pred = _make(((1,),), ("v",))
    gold = _make((("1",),), ("v",))

    assert not results_equivalent(pred, gold, gold_sql="SELECT v FROM x").equivalent
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: `18 passed`. The cell-equality function already implements all three rules; these tests are coverage for the contracts.

If any fail, fix `_cells_equal` so the rules in the spec hold, then re-run.

- [ ] **Step 3: Commit**

```bash
git add tests/unit/execution/test_compare.py
git commit -m "test(execution): cover string case toggle and cross-type cell mismatches"
```

---

## Task 11: Comparator — multiset row equality when no top-level `ORDER BY`

**Files:**
- Modify: `src/evalforge/execution/compare.py`
- Modify: `tests/unit/execution/test_compare.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/execution/test_compare.py`:

```python
@pytest.mark.fast
def test_same_data_different_row_order_equivalent_when_no_order_by() -> None:
    pred = _make(((2, "Bo"), (1, "Ada"), (3, "Cy")), ("id", "name"))
    gold = _make(((1, "Ada"), (2, "Bo"), (3, "Cy")), ("id", "name"))

    report = results_equivalent(pred, gold, gold_sql="SELECT id, name FROM users")

    assert report.equivalent is True


@pytest.mark.fast
def test_multiset_respects_duplicates() -> None:
    pred = _make(((1,), (1,), (2,)), ("v",))
    gold = _make(((1,), (2,), (2,)), ("v",))  # different bag

    assert not results_equivalent(
        pred, gold, gold_sql="SELECT v FROM x"
    ).equivalent
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: 2 failures — the comparator currently compares rows positionally even without `ORDER BY`.

- [ ] **Step 3: Implement multiset comparison via canonical sort key**

In `src/evalforge/execution/compare.py`, add a helper near the top (just after `_cells_equal` would be fine):

```python
def _canonical_cell_key(v: object) -> tuple[str, object]:
    """Build a stable sort key for a cell.

    Floats are rounded to 9 decimals so two cells deemed equal by
    ``math.isclose(rel_tol=1e-6, abs_tol=1e-9)`` produce the same key in
    practice; otherwise positional alignment after sorting could fail even
    when the bags are otherwise equivalent.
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
```

Then change the row-comparison block in `results_equivalent()` so it sorts both sides when the gold SQL has no top-level `ORDER BY`. For now, add a thin helper that always returns False, so this task only adds multiset comparison; ORDER-BY detection lands in the next task:

```python
def _has_top_level_order_by(_sql: str) -> bool:
    return False  # Implemented in the ORDER BY task.
```

Update `results_equivalent()` so the row-loop preamble looks like:

```python
    if _has_top_level_order_by(gold_sql):
        pred_rows = predicted.rows
        gold_rows = gold.rows
    else:
        pred_rows = tuple(sorted(predicted.rows, key=_row_key))
        gold_rows = tuple(sorted(gold.rows, key=_row_key))

    for row_idx, (pr, gr) in enumerate(zip(pred_rows, gold_rows, strict=True)):
        ...  # unchanged cell loop
```

- [ ] **Step 4: Run all comparator tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: `20 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/compare.py tests/unit/execution/test_compare.py
git commit -m "feat(execution): multiset row comparison via canonical sort keys"
```

---

## Task 12: Comparator — top-level `ORDER BY` detection via sqlparse

**Files:**
- Modify: `src/evalforge/execution/compare.py`
- Modify: `tests/unit/execution/test_compare.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/execution/test_compare.py`:

```python
@pytest.mark.fast
def test_order_by_in_gold_makes_row_order_significant() -> None:
    pred = _make(((2,), (1,), (3,)), ("id",))
    gold = _make(((1,), (2,), (3,)), ("id",))

    sql = "SELECT id FROM users ORDER BY id"
    report = results_equivalent(pred, gold, gold_sql=sql)

    assert report.equivalent is False


@pytest.mark.fast
def test_order_by_only_in_subquery_does_not_make_outer_order_significant() -> None:
    pred = _make(((2,), (1,)), ("id",))
    gold = _make(((1,), (2,)), ("id",))

    sql = "SELECT id FROM (SELECT id FROM users ORDER BY name) t"
    report = results_equivalent(pred, gold, gold_sql=sql)

    assert report.equivalent is True


@pytest.mark.fast
def test_order_by_at_top_level_after_cte_is_detected() -> None:
    pred = _make(((2,), (1,)), ("id",))
    gold = _make(((1,), (2,)), ("id",))

    sql = "WITH t AS (SELECT id FROM users) SELECT id FROM t ORDER BY id"
    report = results_equivalent(pred, gold, gold_sql=sql)

    assert report.equivalent is False
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: 2 failures — the gold-with-ORDER-BY test fails because we always treat row order as insignificant; the subquery test passes; the CTE test fails for the same reason.

- [ ] **Step 3: Implement `_has_top_level_order_by` with sqlparse**

In `src/evalforge/execution/compare.py`, replace the placeholder with a real implementation:

```python
import sqlparse
from sqlparse.sql import Parenthesis, TokenList
from sqlparse.tokens import Keyword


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
```

(This walks the parse tree at depth, but skips any parenthesized child — which is precisely what excludes both subqueries and the bodies of CTEs.)

- [ ] **Step 4: Run all comparator tests**

Run: `uv run pytest tests/unit/execution/test_compare.py -q`
Expected: `23 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/execution/compare.py tests/unit/execution/test_compare.py
git commit -m "feat(execution): detect top-level ORDER BY via sqlparse for row ordering"
```

---

## Task 13: Re-export comparator API from `execution.__init__`

**Files:**
- Modify: `src/evalforge/execution/__init__.py`

- [ ] **Step 1: Replace the package init with full re-exports**

Open `src/evalforge/execution/__init__.py` and replace its contents with:

```python
"""Execution layer: deterministic SQL sandbox and result-equivalence comparator."""

from evalforge.execution.compare import EquivalenceReport, results_equivalent
from evalforge.execution.sandbox import QueryResult, execute

__all__ = [
    "EquivalenceReport",
    "QueryResult",
    "execute",
    "results_equivalent",
]
```

- [ ] **Step 2: Verify imports**

Run: `uv run python -c "from evalforge.execution import EquivalenceReport, QueryResult, execute, results_equivalent; print('ok')"`
Expected: prints `ok`.

Run: `uv run pytest -m fast -q`
Expected: `28 passed` (1 smoke + 4 sandbox + 23 comparator).

- [ ] **Step 3: Commit**

```bash
git add src/evalforge/execution/__init__.py
git commit -m "feat(execution): re-export comparator API from package init"
```

---

## Task 14: Property tests — reflexivity, symmetry, multiset invariance

**Files:**
- Create: `tests/property/test_compare_properties.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/property/test_compare_properties.py`:

```python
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
def test_multiset_invariance_under_row_shuffle_when_no_order_by(
    qr: QueryResult, seed: int
) -> None:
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
```

- [ ] **Step 2: Run the property tests**

Run: `uv run pytest tests/property -q`
Expected: `3 passed` with at least 200 examples each.

If Hypothesis discovers a counter-example, treat it as a real bug, fix the comparator (or the strategy if the strategy is generating something the comparator was never meant to support), and re-run before committing.

- [ ] **Step 3: Run the full fast suite**

Run: `uv run pytest -m fast -q`
Expected: `31 passed` (1 smoke + 4 sandbox + 23 comparator + 3 property), well under 10s.

- [ ] **Step 4: Commit**

```bash
git add tests/property/test_compare_properties.py
git commit -m "test(execution): hypothesis properties for comparator (reflexivity/symmetry/multiset)"
```

---

## Task 15: Coverage gate, ruff polish, CHANGELOG entry

**Files:**
- Modify: `CHANGELOG.md`

- [ ] **Step 1: Run ruff format and check**

Run: `uv run ruff format src/evalforge/execution tests/unit/execution tests/property`
Run: `uv run ruff check src/evalforge/execution tests/unit/execution tests/property`
Expected: both report no changes / no diagnostics. If either reports issues, fix them in place and re-run until clean.

- [ ] **Step 2: Verify coverage on the two new modules ≥ 95%**

Run:
```bash
uv run pytest -m fast \
  --cov=src/evalforge/execution \
  --cov-report=term-missing \
  tests/unit/execution tests/property
```
Expected: per-file line-coverage on `sandbox.py` and `compare.py` is ≥ 95% with branch coverage. Identify any uncovered lines from the missing-lines report and add a targeted test if they reflect user-reachable behavior. (Pure defensive `except` paths that only fire on impossible states are acceptable to leave uncovered, but document why in the commit message if any remain.)

- [ ] **Step 3: Append a CHANGELOG entry**

Open `CHANGELOG.md` and append a section dated 2026-05-07 (use the existing file's heading style):

```markdown
## [Unreleased] — 2026-05-07

### Added
- SQL execution sandbox (`src/evalforge/execution/sandbox.py`) running Spider/BIRD-style queries against attached SQLite via DuckDB, with per-query timeouts enforced by a watchdog calling `connection.interrupt()`.
- Result-equivalence comparator (`src/evalforge/execution/compare.py`) with documented equivalence relation: error-aware short-circuits, strict column-name positional matching, multiset row comparison by canonical sort key, top-level `ORDER BY` detection via sqlparse, NULL/bool/numeric-tolerance/string-case cell rules.
- Hypothesis properties (`tests/property/test_compare_properties.py`) covering reflexivity, symmetry, and multiset-invariance.

### Dependencies
- Added `sqlparse>=0.5`.
```

If `CHANGELOG.md` already has an `## [Unreleased]` section, merge into it instead of creating a new one.

- [ ] **Step 4: Final full-suite check**

Run: `uv run pytest -m fast -q`
Expected: `31 passed` in well under 10s.

- [ ] **Step 5: Commit**

```bash
git add CHANGELOG.md
git commit -m "docs: changelog entry for execution sandbox and comparator"
```

---

## Verification

Before marking this plan complete:

- [ ] `uv run pytest -m fast -q` is green and the suite finishes in < 10s.
- [ ] `uv run ruff check src tests` is clean.
- [ ] `uv run ruff format --check src tests` is clean.
- [ ] Branch + line coverage on `src/evalforge/execution/sandbox.py` and `src/evalforge/execution/compare.py` is ≥ 95%.
- [ ] `compare.py`'s module docstring documents the full equivalence relation.
- [ ] `git log` shows tidy Conventional-Commit messages, one per task.
- [ ] No files larger than 1 MB committed.

When all checks hold, the phase is complete per `CLAUDE.md` § "Definition of Done".

---

## Self-Review (skill checklist)

- **Spec coverage:** every section of the design doc maps to at least one task — `QueryResult` (T2), error handling (T3), timeout (T4), `EquivalenceReport` (T6), errored-side rules (T7), structural row/column checks (T8), cell rules (T9–T10), multiset semantics (T11), top-level `ORDER BY` (T12), property tests (T14), coverage and CHANGELOG (T15).
- **Placeholder scan:** no "TBD" / "implement later" / "add appropriate error handling" remain. Every code step shows complete code.
- **Type consistency:** `QueryResult`, `EquivalenceReport`, `results_equivalent`, `_cells_equal`, `_canonical_cell_key`, `_row_key`, `_has_top_level_order_by`, `execute` — names and signatures match across tasks.
