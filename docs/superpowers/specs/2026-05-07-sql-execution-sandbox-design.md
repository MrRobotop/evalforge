# SQL Execution Sandbox & Result Equivalence Comparator — Design

**Status:** Approved 2026-05-07
**Owner:** Rishabh Patil
**Scope:** First implementation phase of `evalforge` — the deterministic execution layer that every downstream metric (execution accuracy, exact match, judge-based) ultimately depends on.

---

## 1. Problem & Goals

To score an LLM on text-to-SQL we must be able to:

1. Execute predicted and gold SQL against the same database **safely and deterministically** — read-only, with a hard timeout, never crashing the eval runner.
2. Decide whether two result sets are *equivalent* for the purposes of execution accuracy, with semantics that are explicitly defined and tested.

The two responsibilities are split into two modules so that the comparator can be reasoned about and tested independently of any database.

| Module | Responsibility |
|---|---|
| `src/evalforge/execution/sandbox.py` | Run a single SQL string against a SQLite database file; return raw rows + metadata or an error. **No** comparison logic. |
| `src/evalforge/execution/compare.py` | Decide equivalence of two `QueryResult`s. **No** database access. |

This separation lets us swap in stricter or laxer comparators (e.g. Spider-style positional-content matching) later, without touching the executor.

---

## 2. Hard Decisions (with rationale)

| Decision | Choice | Why |
|---|---|---|
| Timeout enforcement | Worker thread + `threading.Timer` calling `connection.interrupt()` | In-process, ~free; standard DuckDB pattern; deterministic. Subprocess adds 50-200 ms per query and complicates testing. |
| Read-only enforcement | Rely on `ATTACH ... (TYPE sqlite, READ_ONLY)` only | DuckDB blocks writes at the storage layer. SQL-level parsing adds work without adding safety. Errored writes show up as `duckdb.Error` in the `QueryResult`. |
| ORDER BY detection | `sqlparse`, top-level only | Correctly ignores `ORDER BY` in subqueries and CTEs. A naive regex would over-match. Adds one small dependency. |
| Column equality | Same count, same names, same order | Stricter than canonical Spider exec-accuracy (which is positional-content-only). Stricter is easier to debug and easier to relax later via a flag than vice versa. |
| Error handling | Catch `duckdb.Error`, `duckdb.InterruptException`, `concurrent.futures.TimeoutError`. Let everything else propagate. | Unexpected exceptions are bugs, not eval results. Hiding them masks regressions. |
| Result row representation | `tuple[tuple[Any, ...], ...]` (raw `fetchall()`) | The sandbox returns DuckDB's verbatim values. All lossy comparison rules live in the comparator. No pandas in the executor. |

---

## 3. `sandbox.py` — Public API

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class QueryResult:
    rows: tuple[tuple[Any, ...], ...]   # In the order DuckDB returned them.
    columns: tuple[str, ...]            # Column names, in SELECT order.
    row_count: int                      # len(rows). Convenience for callers/reporters.
    elapsed_ms: float                   # Wall-clock time spent inside execute().
    error: str | None = None            # None on success.
    timed_out: bool = False             # True iff the watchdog interrupted execution.


def execute(
    db_path: str | Path,
    sql: str,
    *,
    timeout_s: float = 5.0,
) -> QueryResult: ...
```

### Behavior

- Opens a fresh in-process DuckDB connection per call. Per-call cost is sub-ms; statelessness avoids cross-query pollution.
- Loads the SQLite extension implicitly via `ATTACH '<db_path>' AS db (TYPE sqlite, READ_ONLY)`, then `USE db`, then runs the SQL.
- Wraps execution in a `concurrent.futures.ThreadPoolExecutor` worker; arms a `threading.Timer(timeout_s, conn.interrupt)` on the main thread.
- Returns a `QueryResult` in **all** cases — never raises for SQL errors or timeouts.
- Caught exceptions:
  - `duckdb.Error` → `error=str(e)`, `timed_out=False`.
  - `duckdb.InterruptException` (or the OS-equivalent the watchdog produces) → `error="timeout"`, `timed_out=True`.
  - `concurrent.futures.TimeoutError` → `error="timeout"`, `timed_out=True` (covers the case where `interrupt()` is too slow).
- Anything else propagates (those are runner/library bugs, not evaluation outcomes).

### Non-goals

- No connection pooling, no query rewriting, no schema introspection — all out of scope for this phase. Each will earn its own design when justified.

---

## 4. `compare.py` — Public API & Equivalence Relation

```python
@dataclass(frozen=True)
class EquivalenceReport:
    equivalent: bool
    reason: str | None = None  # Populated whenever equivalent is False.

def results_equivalent(
    predicted: QueryResult,
    gold: QueryResult,
    gold_sql: str,
    *,
    float_rel_tol: float = 1e-6,
    float_abs_tol: float = 1e-9,
    case_sensitive_strings: bool = True,
) -> EquivalenceReport: ...
```

### Equivalence relation (canonical, documented in module docstring)

`predicted` and `gold` are **equivalent** iff *all* of the following hold:

1. `predicted.error is None and gold.error is None`. Errored results are never equivalent — even when both errored. Reason carries both error strings.
2. `len(predicted.columns) == len(gold.columns)`.
3. For every index `i`, `predicted.columns[i].strip() == gold.columns[i].strip()` (case-sensitive; DuckDB normalizes case). Mismatches surface the offending index in `reason`.
4. `len(predicted.rows) == len(gold.rows)`.
5. The row collections compare equal under cell-equality:
   - If `gold_sql` contains a **top-level** `ORDER BY` (sqlparse-detected, ignoring subqueries and CTEs), compare positionally.
   - Otherwise, compare as multisets — sort both row collections by a canonical key (`tuple` of `(type_name, repr(value))` per cell) and compare positionally.

### Cell equality

| Predicate | Outcome |
|---|---|
| Both `None` | Equal |
| One `None`, one not | Not equal |
| Both `bool` | Identity equality (and `bool` never equals `int`, even though Python says `True == 1`) |
| Both numeric (`int`, `float`, `Decimal`) and **not** bool | `math.isclose(rel_tol=float_rel_tol, abs_tol=float_abs_tol)`; NaN never equal |
| Both `str` | `==`, or `.casefold()` if `case_sensitive_strings=False` |
| Both `bytes` / `date` / `datetime` | `==` |
| Mismatched types (e.g. `1` vs `"1"`) | Not equal |

### Why `EquivalenceReport` carries a `reason`

When a model's accuracy drops 3 points overnight, you need to grep regression rows for *why*, not re-run them under a debugger. The report's `reason` is a human-readable diff like `"row count differs: 5 vs 7"` or `"column[2] differs: 'avg' vs 'mean'"`. Reporters and the dashboard surface this directly.

---

## 5. Edge Cases — Explicit Behavior

| Case | Behavior |
|---|---|
| Predicted returns extra columns | Not equivalent — column count differs. |
| Predicted returns wrong types | Not equivalent — first mismatching cell named in reason. |
| Predicted times out | `QueryResult(error="timeout", timed_out=True)`; never equivalent. |
| Predicted raises (syntax, missing column, etc.) | `QueryResult(error="<duckdb msg>")`; never equivalent. |
| Both result sets empty, columns match | Equivalent (empty multiset == empty multiset). |
| One side empty, other not | Not equivalent. |
| Aggregate single-row result | Same path; multiset of size 1. |
| Both sides errored | Not equivalent — reason: `"both errored: <pred>; <gold>"`. |
| `ORDER BY` in subquery / CTE only | Treated as unordered (sqlparse top-level check). |
| `bool` result vs `int` result | Not equal (defends against Python's `True == 1`). |

---

## 6. File Plan

```
src/evalforge/execution/
  __init__.py        (re-export QueryResult, execute, EquivalenceReport, results_equivalent)
  sandbox.py         (NEW)
  compare.py         (NEW)

tests/unit/execution/
  __init__.py        (NEW)
  test_sandbox.py    (NEW)
  test_compare.py    (NEW)

tests/property/
  test_compare_properties.py   (NEW)
```

All tests marked `@pytest.mark.fast`; suite must stay under the 10s budget set in `pyproject.toml`.

---

## 7. Test Plan (TDD, RED → GREEN per task)

### `test_sandbox.py`

- Identical SELECTs round-trip identical results.
- Malformed SQL → `error` populated, no exception raised.
- Timeout → `timed_out=True`, `error="timeout"`, total elapsed ≤ `timeout_s + 0.5s`.
- `elapsed_ms > 0` on success.
- Attached SQLite file (built fresh in `tmp_path`) returns correct rows.
- Write attempt against attached DB returns `error`, not exception.

### `test_compare.py` (no DB; hand-built `QueryResult`s)

- Identical → equivalent.
- Different row order, no `ORDER BY` → equivalent.
- Different row order, gold has `ORDER BY` → not equivalent.
- Different column order with same names → not equivalent (positional names differ).
- Different column names → not equivalent; `reason` names the offending index.
- Floats within `rel_tol` → equivalent; outside → not.
- `None` vs `None` → equivalent; `None` vs `0` → not.
- Type mismatch (`1` vs `"1"`) → not equivalent.
- `bool(True)` vs `int(1)` → not equivalent.
- Both errored → not equivalent; reason includes both messages.
- One side empty / one not → not equivalent.
- Top-level `ORDER BY` triggers ordered comparison; `ORDER BY` only inside a subquery does not.
- `case_sensitive_strings=False` toggle works.

### `test_compare_properties.py` (Hypothesis)

- **Reflexivity:** `results_equivalent(r, r, sql)` is True for any well-formed `QueryResult` with JSON-serializable scalar cells.
- **Symmetry:** `equiv(a, b).equivalent == equiv(b, a).equivalent`.
- **Multiset invariance (no `ORDER BY`):** shuffling rows preserves equivalence.
- Run with at least 100 examples per property.

---

## 8. Dependency Changes

Add to `[project.dependencies]` in `pyproject.toml`:

- `sqlparse>=0.5` — top-level `ORDER BY` detection.

DuckDB's SQLite extension auto-loads on first `ATTACH ... (TYPE sqlite, READ_ONLY)`; no extra dependency.

---

## 9. Out of Scope

- Schema introspection / catalog access.
- Streaming large result sets (Spider/BIRD result sets are tiny).
- Connection pooling or async execution at the sandbox layer (the runner orchestrator handles concurrency).
- Comparators for other metrics (exact match, component match) — they will live in `src/evalforge/metrics/`.

---

## 10. Definition of Done (per CLAUDE.md §"Definition of Done")

- [ ] `pytest -m fast tests/unit/execution tests/property` is green.
- [ ] Coverage on `sandbox.py` and `compare.py` ≥ 95% (line + branch).
- [ ] `ruff check` and `ruff format --check` clean.
- [ ] `compare.py` module docstring documents the equivalence relation in full.
- [ ] `CHANGELOG.md` entry added.
- [ ] README does **not** require updating yet (no user-facing surface is exposed in this phase).
