"""Typed dataset records and SQLite schema introspection.

This module provides:
- ``EvalExample``: a frozen Pydantic model for one question-and-gold-SQL
  pair from a benchmark dataset.
- ``Column`` and ``SchemaIntrospector``: tools for rendering the static
  schema of a SQLite database into byte-stable ``CREATE TABLE`` text used
  in prompts.
"""

from __future__ import annotations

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
