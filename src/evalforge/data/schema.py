"""Typed dataset records and SQLite schema introspection.

This module provides:
- ``EvalExample``: a frozen Pydantic model for one question-and-gold-SQL
  pair from a benchmark dataset.
- ``Column`` and ``SchemaIntrospector``: tools for rendering the static
  schema of a SQLite database into byte-stable ``CREATE TABLE`` text used
  in prompts.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class EvalExample(BaseModel):
    """One question-and-gold-SQL pair from a benchmark dataset."""

    id: str
    question: str
    db_id: str
    gold_sql: str
    difficulty: str
    dataset_name: Literal["spider", "bird"]
    evidence: str | None = None
    db_path: Path

    model_config = ConfigDict(frozen=True)


@dataclass(frozen=True)
class Column:
    """One row of a SQLite ``PRAGMA table_info`` result."""

    name: str
    type: str
    nullable: bool
    primary_key: bool


class SchemaIntrospector:
    """Read-only schema reader for a SQLite database file.

    All methods open and close their own connection. There is no caching at
    this layer; callers that need caching should add it.
    """

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)

    @classmethod
    def from_example(cls, example: EvalExample) -> SchemaIntrospector:
        """Build an introspector for ``example.db_path``."""
        return cls(example.db_path)

    def _connect(self) -> sqlite3.Connection:
        # Read-only URI form; works on any path with no extra setup.
        uri = f"file:{self._db_path.as_posix()}?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def list_tables(self) -> list[str]:
        """Return user-defined tables in alphabetical order."""
        sql = (
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
        with closing(self._connect()) as con:
            return [row[0] for row in con.execute(sql)]

    def list_columns(self, table: str) -> list[Column]:
        """Return ``Column`` rows for ``table`` in PRAGMA order."""
        # PRAGMA table_info returns: cid, name, type, notnull, dflt_value, pk
        # Identifier interpolation is required (PRAGMA does not bind params);
        # the table name is sourced from list_tables(), which returns sqlite_master
        # contents — no user input.
        sql = f'PRAGMA table_info("{table}")'
        with closing(self._connect()) as con:
            rows = list(con.execute(sql))
        return [
            Column(
                name=row[1],
                type=row[2],
                nullable=(row[3] == 0),
                primary_key=(row[5] >= 1),
            )
            for row in rows
        ]

    def list_foreign_keys(self, table: str) -> list[tuple[str, str, str]]:
        """Return ``(from_column, ref_table, ref_column)`` for each FK.

        Composite foreign keys appear as multiple tuples (one per ``seq``);
        Spider/BIRD use only single-column FKs in practice but the API
        does not collapse seq groups.
        """
        sql = f'PRAGMA foreign_key_list("{table}")'
        with closing(self._connect()) as con:
            rows = list(con.execute(sql))
        # PRAGMA returns: id, seq, table, from, to, on_update, on_delete, match
        return [(row[3], row[2], row[4]) for row in rows]

    def create_table_ddl(self) -> str:
        """Render every user table as ``CREATE TABLE ...;`` text.

        Tables are alphabetical by name; columns appear in declared order;
        identifiers are double-quoted; foreign keys are emitted as
        table-level constraints. Output ends with a single trailing newline.
        """
        chunks: list[str] = []
        for table in self.list_tables():
            cols = self.list_columns(table)
            fks = self.list_foreign_keys(table)
            lines: list[str] = []
            for col in cols:
                line = f'    "{col.name}" {col.type}'
                if not col.nullable:
                    line += " NOT NULL"
                if col.primary_key:
                    line += " PRIMARY KEY"
                lines.append(line)
            for from_col, ref_table, ref_col in fks:
                lines.append(
                    f'    FOREIGN KEY ("{from_col}") REFERENCES "{ref_table}" ("{ref_col}")'
                )
            body = ",\n".join(lines)
            chunks.append(f'CREATE TABLE "{table}" (\n{body}\n);')
        return "\n\n".join(chunks) + "\n"
