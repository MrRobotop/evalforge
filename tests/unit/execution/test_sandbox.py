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
