# Dataset Loading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build typed Spider+BIRD dev-set loaders, a `SchemaIntrospector` that renders byte-stable `CREATE TABLE` text, and a CLI that fetches Spider via HuggingFace + prints BIRD's manual instructions.

**Architecture:** Two pure modules in `src/evalforge/data/` — `schema.py` holds the `EvalExample` Pydantic model and the `SchemaIntrospector` (sqlite3 stdlib, read-only); `loaders.py` does JSON-to-`EvalExample` translation per dataset, resolving `EVALFORGE_DATA_ROOT`. A `scripts/download_data.py` Click CLI wraps `huggingface_hub.snapshot_download` for Spider and prints manual instructions for BIRD. A `@pytest.mark.slow` health test calls Phase-1 `execute()` against 50 sampled gold queries from each dataset.

**Tech Stack:** Python 3.11+, Pydantic v2, sqlite3 stdlib, huggingface_hub, click, pytest, hypothesis (for any property tests we add later).

**Reference spec:** `docs/superpowers/specs/2026-05-07-dataset-loading-design.md`.

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `pyproject.toml` | modify | Add `huggingface_hub>=0.20` runtime dep |
| `.env.example` | modify | Add `HF_TOKEN=` line |
| `src/evalforge/data/__init__.py` | modify | Re-export `EvalExample`, `Column`, `SchemaIntrospector`, `load_spider_dev`, `load_bird_dev` |
| `src/evalforge/data/schema.py` | create | `EvalExample`, `Column`, `SchemaIntrospector` |
| `src/evalforge/data/loaders.py` | create | `load_spider_dev`, `load_bird_dev` |
| `scripts/__init__.py` | create | Empty package marker |
| `scripts/download_data.py` | create | Click CLI: `spider` and `bird` subcommands |
| `tests/fixtures/__init__.py` | create | Package marker (so `tests/fixtures/` is treated as a package by pytest's collector — keeps relative paths predictable) |
| `tests/fixtures/build_tiny_db.py` | create | Standalone generator for `tiny.sqlite` (run once, output committed) |
| `tests/fixtures/tiny.sqlite` | create | 3-table SQLite, < 32 KB |
| `tests/fixtures/tiny_spider_dev.json` | create | 3 Spider-shaped examples targeting `tiny` |
| `tests/fixtures/tiny_bird_dev.json` | create | 3 BIRD-shaped examples targeting `tiny` |
| `tests/unit/data/__init__.py` | create | Package marker |
| `tests/unit/data/test_schema.py` | create | Schema/introspector unit tests |
| `tests/unit/data/test_loaders.py` | create | Loader unit tests |
| `tests/unit/scripts/__init__.py` | create | Package marker |
| `tests/unit/scripts/test_download_cli.py` | create | CLI smoke tests (`--help`, idempotent skip) |
| `tests/slow/__init__.py` | create | Package marker |
| `tests/slow/test_dataset_health.py` | create | `@pytest.mark.slow` cross-phase integration |
| `CHANGELOG.md` | modify | Append `[Unreleased]` entry |

Build order: deps & fixtures → `EvalExample` → `SchemaIntrospector` (incrementally) → loaders → re-exports → download CLI → slow test → polish.

---

## Task 1: Add `huggingface_hub`, `HF_TOKEN`, scripts package, and test scaffolding

**Files:**
- Modify: `pyproject.toml`
- Modify: `.env.example`
- Create: `scripts/__init__.py` (empty)
- Create: `tests/fixtures/__init__.py` (empty)
- Create: `tests/unit/data/__init__.py` (empty)
- Create: `tests/unit/scripts/__init__.py` (empty)
- Create: `tests/slow/__init__.py` (empty)

- [ ] **Step 1: Add `huggingface_hub>=0.20` to runtime deps**

In `pyproject.toml`, in the `dependencies = [ ... ]` block, add `"huggingface_hub>=0.20"` immediately after the `"sqlparse>=0.5"` line that Phase 1 added.

- [ ] **Step 2: Add `HF_TOKEN` to `.env.example`**

Append to `.env.example`:

```
# Optional: HuggingFace token for gated datasets (Spider).
HF_TOKEN=
```

- [ ] **Step 3: Sync the environment**

Run: `uv sync`
Expected: resolves `huggingface_hub` and its transitive deps; existing packages unchanged.

- [ ] **Step 4: Create the empty package markers**

Create each of these as **empty** files:
- `scripts/__init__.py`
- `tests/fixtures/__init__.py`
- `tests/unit/data/__init__.py`
- `tests/unit/scripts/__init__.py`
- `tests/slow/__init__.py`

- [ ] **Step 5: Verify baseline still green**

Run: `uv run pytest -m fast -q`
Expected: `34 passed` (the Phase-1 suite, unchanged).

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml uv.lock .env.example scripts/__init__.py tests/fixtures/__init__.py tests/unit/data/__init__.py tests/unit/scripts/__init__.py tests/slow/__init__.py
git commit -m "chore: add huggingface_hub dep and Phase-2 test scaffolding"
```

---

## Task 2: Generate and commit `tests/fixtures/tiny.sqlite` plus its build script

**Files:**
- Create: `tests/fixtures/build_tiny_db.py`
- Create: `tests/fixtures/tiny.sqlite` (binary; output of build script)

- [ ] **Step 1: Write the build script**

Create `tests/fixtures/build_tiny_db.py`:

```python
"""Build tests/fixtures/tiny.sqlite.

Run with: ``uv run python tests/fixtures/build_tiny_db.py``

The output is committed to git so tests run offline. Re-run only when the
schema or row data needs to change. Keep the resulting binary < 32 KB.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

OUT = Path(__file__).parent / "tiny.sqlite"


def main() -> None:
    if OUT.exists():
        OUT.unlink()
    con = sqlite3.connect(OUT)
    con.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER
        );
        CREATE TABLE products (
            sku TEXT PRIMARY KEY,
            label TEXT,
            price REAL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            sku TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (sku) REFERENCES products (sku)
        );

        INSERT INTO users (id, name, age) VALUES
            (1, 'Ada', 36),
            (2, 'Bo', 41),
            (3, 'Cy', 22);

        INSERT INTO products (sku, label, price) VALUES
            ('A1', 'Widget', 9.99),
            ('A2', 'Gadget', 19.50),
            ('B1', 'Gizmo', 4.25);

        INSERT INTO orders (id, user_id, sku) VALUES
            (1, 1, 'A1'),
            (2, 1, 'B1'),
            (3, 2, 'A2');
        """
    )
    con.commit()
    con.close()
    size = OUT.stat().st_size
    print(f"Wrote {OUT} ({size} bytes)")
    if size > 32 * 1024:
        raise SystemExit(f"tiny.sqlite is too large ({size} bytes); investigate")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the build script to produce the SQLite file**

Run: `uv run python tests/fixtures/build_tiny_db.py`
Expected: prints `Wrote .../tiny.sqlite (NNNN bytes)` with NNNN < 32768.

- [ ] **Step 3: Verify the fixture round-trips**

Run:
```bash
uv run python -c "import sqlite3; c=sqlite3.connect('tests/fixtures/tiny.sqlite'); print([r[0] for r in c.execute(\"SELECT name FROM sqlite_master WHERE type='table' ORDER BY name\")])"
```
Expected: `['orders', 'products', 'users']`.

- [ ] **Step 4: Verify `pytest` still passes**

Run: `uv run pytest -m fast -q`
Expected: `34 passed` (no new tests yet, just verifying nothing broke).

- [ ] **Step 5: Commit**

```bash
git add tests/fixtures/build_tiny_db.py tests/fixtures/tiny.sqlite
git commit -m "test: add tiny.sqlite fixture and its reproducible build script"
```

---

## Task 3: Add `EvalExample` Pydantic model and basic tests

**Files:**
- Create: `src/evalforge/data/schema.py`
- Create: `tests/unit/data/test_schema.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/data/test_schema.py`:

```python
"""Unit tests for EvalExample and SchemaIntrospector."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge.data.schema import EvalExample


FIXTURE_DB = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"


def _example(**overrides: object) -> EvalExample:
    defaults: dict[str, object] = {
        "id": "spider_tiny_0001",
        "question": "How many users are there?",
        "db_id": "tiny",
        "gold_sql": "SELECT count(*) FROM users",
        "difficulty": "easy",
        "dataset_name": "spider",
        "evidence": None,
        "db_path": FIXTURE_DB,
    }
    defaults.update(overrides)
    return EvalExample(**defaults)


@pytest.mark.fast
def test_eval_example_round_trip() -> None:
    ex = _example()
    again = EvalExample.model_validate(ex.model_dump())
    assert again == ex


@pytest.mark.fast
def test_eval_example_rejects_unknown_dataset_name() -> None:
    with pytest.raises(ValidationError):
        _example(dataset_name="bogus")


@pytest.mark.fast
def test_eval_example_is_frozen() -> None:
    ex = _example()
    with pytest.raises(ValidationError):
        ex.question = "mutated"  # type: ignore[misc]


@pytest.mark.fast
def test_eval_example_evidence_optional() -> None:
    spider = _example()
    bird = _example(dataset_name="bird", id="bird_tiny_0001", evidence="hint!")
    assert spider.evidence is None
    assert bird.evidence == "hint!"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.data.schema'`.

- [ ] **Step 3: Write the minimal implementation**

Create `src/evalforge/data/schema.py`:

```python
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
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/data/schema.py tests/unit/data/test_schema.py
git commit -m "feat(data): add EvalExample frozen Pydantic model"
```

---

## Task 4: Add `Column` dataclass and `SchemaIntrospector.list_tables`

**Files:**
- Modify: `src/evalforge/data/schema.py`
- Modify: `tests/unit/data/test_schema.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/data/test_schema.py`:

```python
from evalforge.data.schema import Column, SchemaIntrospector


@pytest.mark.fast
def test_introspector_lists_user_tables_alphabetical() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    assert insp.list_tables() == ["orders", "products", "users"]


@pytest.mark.fast
def test_introspector_excludes_sqlite_internal_tables() -> None:
    # tiny.sqlite has no sqlite_* tables but the filter should still apply.
    insp = SchemaIntrospector(FIXTURE_DB)
    tables = insp.list_tables()
    assert all(not t.startswith("sqlite_") for t in tables)


@pytest.mark.fast
def test_introspector_accepts_str_or_path() -> None:
    a = SchemaIntrospector(FIXTURE_DB).list_tables()
    b = SchemaIntrospector(str(FIXTURE_DB)).list_tables()
    assert a == b


@pytest.mark.fast
def test_column_dataclass_is_frozen() -> None:
    col = Column(name="id", type="INTEGER", nullable=False, primary_key=True)
    with pytest.raises(Exception):  # FrozenInstanceError or AttributeError
        col.name = "other"  # type: ignore[misc]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: FAIL with `ImportError: cannot import name 'Column'` (or `SchemaIntrospector`).

- [ ] **Step 3: Add `Column` and `SchemaIntrospector.list_tables`**

In `src/evalforge/data/schema.py`, add the following imports at the top (in addition to what's already there):

```python
import sqlite3
from contextlib import closing
from dataclasses import dataclass
```

And append after the `EvalExample` class:

```python
@dataclass(frozen=True)
class Column:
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
    def from_example(cls, example: EvalExample) -> "SchemaIntrospector":
        return cls(example.db_path)

    def _connect(self) -> sqlite3.Connection:
        # Read-only URI form; works on any path with no extra setup.
        uri = f"file:{self._db_path.as_posix()}?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def list_tables(self) -> list[str]:
        sql = (
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        )
        with closing(self._connect()) as con:
            return [row[0] for row in con.execute(sql)]
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: `8 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/data/schema.py tests/unit/data/test_schema.py
git commit -m "feat(data): add Column and SchemaIntrospector.list_tables"
```

---

## Task 5: `SchemaIntrospector.list_columns`

**Files:**
- Modify: `src/evalforge/data/schema.py`
- Modify: `tests/unit/data/test_schema.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/data/test_schema.py`:

```python
@pytest.mark.fast
def test_introspector_lists_columns_in_declared_order() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    cols = insp.list_columns("users")
    assert [c.name for c in cols] == ["id", "name", "age"]


@pytest.mark.fast
def test_introspector_columns_capture_pk_and_nullable() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    cols = {c.name: c for c in insp.list_columns("users")}
    assert cols["id"].primary_key is True
    assert cols["name"].primary_key is False
    assert cols["name"].nullable is False  # NOT NULL
    assert cols["age"].nullable is True
    assert cols["id"].type == "INTEGER"
    assert cols["name"].type == "TEXT"


@pytest.mark.fast
def test_introspector_columns_for_text_pk() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    cols = {c.name: c for c in insp.list_columns("products")}
    assert cols["sku"].primary_key is True
    assert cols["sku"].type == "TEXT"
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: 3 failures (`AttributeError: 'SchemaIntrospector' object has no attribute 'list_columns'`).

- [ ] **Step 3: Add `list_columns`**

In `src/evalforge/data/schema.py`, add this method to `SchemaIntrospector`, after `list_tables`:

```python
    def list_columns(self, table: str) -> list[Column]:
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
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: `11 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/data/schema.py tests/unit/data/test_schema.py
git commit -m "feat(data): add SchemaIntrospector.list_columns"
```

---

## Task 6: `SchemaIntrospector.list_foreign_keys`

**Files:**
- Modify: `src/evalforge/data/schema.py`
- Modify: `tests/unit/data/test_schema.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/data/test_schema.py`:

```python
@pytest.mark.fast
def test_introspector_lists_foreign_keys_for_orders() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    fks = insp.list_foreign_keys("orders")
    # Order from PRAGMA is the order they were declared in.
    assert ("user_id", "users", "id") in fks
    assert ("sku", "products", "sku") in fks
    assert len(fks) == 2


@pytest.mark.fast
def test_introspector_no_foreign_keys_on_users() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    assert insp.list_foreign_keys("users") == []
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: 2 failures (`AttributeError: ... 'list_foreign_keys'`).

- [ ] **Step 3: Add `list_foreign_keys`**

In `src/evalforge/data/schema.py`, add this method to `SchemaIntrospector`:

```python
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
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: `13 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/data/schema.py tests/unit/data/test_schema.py
git commit -m "feat(data): add SchemaIntrospector.list_foreign_keys"
```

---

## Task 7: `SchemaIntrospector.create_table_ddl` (byte-stable rendering)

**Files:**
- Modify: `src/evalforge/data/schema.py`
- Modify: `tests/unit/data/test_schema.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/data/test_schema.py`:

```python
@pytest.mark.fast
def test_create_table_ddl_is_stable_across_calls() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    a = insp.create_table_ddl()
    b = insp.create_table_ddl()
    assert a == b


@pytest.mark.fast
def test_create_table_ddl_lists_tables_alphabetically() -> None:
    ddl = SchemaIntrospector(FIXTURE_DB).create_table_ddl()
    # The three CREATE TABLE statements must appear in alphabetical order.
    pos_orders = ddl.index('CREATE TABLE "orders"')
    pos_products = ddl.index('CREATE TABLE "products"')
    pos_users = ddl.index('CREATE TABLE "users"')
    assert pos_orders < pos_products < pos_users


@pytest.mark.fast
def test_create_table_ddl_includes_columns_and_types() -> None:
    ddl = SchemaIntrospector(FIXTURE_DB).create_table_ddl()
    assert '"id" INTEGER' in ddl
    assert '"name" TEXT NOT NULL' in ddl
    assert '"sku" TEXT' in ddl
    assert '"price" REAL' in ddl


@pytest.mark.fast
def test_create_table_ddl_renders_primary_keys() -> None:
    ddl = SchemaIntrospector(FIXTURE_DB).create_table_ddl()
    # users.id and products.sku are primary keys.
    assert '"id" INTEGER PRIMARY KEY' in ddl or '"id" INTEGER NOT NULL PRIMARY KEY' in ddl
    assert '"sku" TEXT PRIMARY KEY' in ddl or '"sku" TEXT NOT NULL PRIMARY KEY' in ddl


@pytest.mark.fast
def test_create_table_ddl_renders_foreign_keys() -> None:
    ddl = SchemaIntrospector(FIXTURE_DB).create_table_ddl()
    assert 'FOREIGN KEY ("user_id") REFERENCES "users" ("id")' in ddl
    assert 'FOREIGN KEY ("sku") REFERENCES "products" ("sku")' in ddl


@pytest.mark.fast
def test_create_table_ddl_ends_with_newline() -> None:
    ddl = SchemaIntrospector(FIXTURE_DB).create_table_ddl()
    assert ddl.endswith("\n")
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: 6 failures (`AttributeError: ... 'create_table_ddl'`).

- [ ] **Step 3: Add `create_table_ddl`**

In `src/evalforge/data/schema.py`, add this method to `SchemaIntrospector`:

```python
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
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: `19 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/data/schema.py tests/unit/data/test_schema.py
git commit -m "feat(data): SchemaIntrospector.create_table_ddl with byte-stable output"
```

---

## Task 8: `SchemaIntrospector.from_example` smoke test

**Files:**
- Modify: `tests/unit/data/test_schema.py`

- [ ] **Step 1: Write the test (the implementation already exists from Task 4)**

Append to `tests/unit/data/test_schema.py`:

```python
@pytest.mark.fast
def test_introspector_from_example_round_trip() -> None:
    ex = _example()
    insp = SchemaIntrospector.from_example(ex)
    assert insp.list_tables() == ["orders", "products", "users"]
```

- [ ] **Step 2: Run the test**

Run: `uv run pytest tests/unit/data/test_schema.py -q`
Expected: `20 passed` (the classmethod was added in Task 4; this just exercises it).

- [ ] **Step 3: Commit**

```bash
git add tests/unit/data/test_schema.py
git commit -m "test(data): cover SchemaIntrospector.from_example classmethod"
```

---

## Task 9: Add Spider + BIRD JSON fixtures

**Files:**
- Create: `tests/fixtures/tiny_spider_dev.json`
- Create: `tests/fixtures/tiny_bird_dev.json`

- [ ] **Step 1: Write `tiny_spider_dev.json`**

Create `tests/fixtures/tiny_spider_dev.json`:

```json
[
  {
    "db_id": "tiny",
    "question": "How many users are there?",
    "query": "SELECT count(*) FROM users",
    "difficulty": "easy"
  },
  {
    "db_id": "tiny",
    "question": "List the names of users older than 30.",
    "query": "SELECT name FROM users WHERE age > 30",
    "difficulty": "easy"
  },
  {
    "db_id": "tiny",
    "question": "Show product labels and prices for users who placed an order.",
    "query": "SELECT DISTINCT p.label, p.price FROM products p JOIN orders o ON o.sku = p.sku",
    "difficulty": "medium"
  }
]
```

- [ ] **Step 2: Write `tiny_bird_dev.json`**

Create `tests/fixtures/tiny_bird_dev.json`:

```json
[
  {
    "db_id": "tiny",
    "question": "How many users are there?",
    "SQL": "SELECT count(*) FROM users",
    "difficulty": "simple",
    "evidence": "users count means count(*) on the users table"
  },
  {
    "db_id": "tiny",
    "question": "What is the average product price?",
    "SQL": "SELECT avg(price) FROM products",
    "difficulty": "simple",
    "evidence": "average means avg() aggregation"
  },
  {
    "db_id": "tiny",
    "question": "Which user placed the most orders?",
    "SQL": "SELECT u.name FROM users u JOIN orders o ON o.user_id = u.id GROUP BY u.id ORDER BY count(*) DESC LIMIT 1",
    "difficulty": "moderate",
    "evidence": "the most means ORDER BY count(*) DESC LIMIT 1"
  }
]
```

- [ ] **Step 3: Verify the JSON parses**

Run:
```bash
uv run python -c "import json,pathlib; print(len(json.loads(pathlib.Path('tests/fixtures/tiny_spider_dev.json').read_text())), len(json.loads(pathlib.Path('tests/fixtures/tiny_bird_dev.json').read_text())))"
```
Expected: `3 3`.

- [ ] **Step 4: Commit**

```bash
git add tests/fixtures/tiny_spider_dev.json tests/fixtures/tiny_bird_dev.json
git commit -m "test(data): add 3-example Spider+BIRD JSON fixtures targeting tiny.sqlite"
```

---

## Task 10: `load_spider_dev` happy path

**Files:**
- Create: `src/evalforge/data/loaders.py`
- Create: `tests/unit/data/test_loaders.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/data/test_loaders.py`:

```python
"""Unit tests for Spider + BIRD loaders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from evalforge.data.loaders import load_bird_dev, load_spider_dev
from evalforge.data.schema import EvalExample


FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
TINY_DB = FIXTURES / "tiny.sqlite"
TINY_SPIDER_JSON = FIXTURES / "tiny_spider_dev.json"
TINY_BIRD_JSON = FIXTURES / "tiny_bird_dev.json"


def _materialize_spider(root: Path) -> None:
    """Lay out a fake Spider directory under ``root``."""
    (root / "spider" / "database" / "tiny").mkdir(parents=True, exist_ok=True)
    shutil.copy(TINY_DB, root / "spider" / "database" / "tiny" / "tiny.sqlite")
    shutil.copy(TINY_SPIDER_JSON, root / "spider" / "dev.json")


def _materialize_bird(root: Path) -> None:
    (root / "bird" / "dev" / "dev_databases" / "tiny").mkdir(parents=True, exist_ok=True)
    shutil.copy(TINY_DB, root / "bird" / "dev" / "dev_databases" / "tiny" / "tiny.sqlite")
    shutil.copy(TINY_BIRD_JSON, root / "bird" / "dev" / "dev.json")


@pytest.mark.fast
def test_load_spider_dev_returns_three_typed_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_spider_dev()

    assert len(examples) == 3
    assert all(isinstance(e, EvalExample) for e in examples)
    assert {e.dataset_name for e in examples} == {"spider"}
    assert all(e.evidence is None for e in examples)
    assert {e.db_id for e in examples} == {"tiny"}
    assert all(e.db_path.exists() and e.db_path.is_file() for e in examples)


@pytest.mark.fast
def test_load_spider_dev_id_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

    _materialize_spider(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_spider_dev()
    for e in examples:
        assert re.fullmatch(r"spider_[a-z0-9_]+_\d{4}", e.id), f"bad id: {e.id}"


@pytest.mark.fast
def test_load_spider_dev_results_sorted_by_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_spider_dev()
    ids = [e.id for e in examples]
    assert ids == sorted(ids)
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/unit/data/test_loaders.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.data.loaders'`.

- [ ] **Step 3: Write the loader**

Create `src/evalforge/data/loaders.py`:

```python
"""Spider and BIRD dev-set loaders.

Both loaders read JSON files laid out under a directory rooted at
``$EVALFORGE_DATA_ROOT`` (default ``./data``) and emit ``EvalExample``
instances. They never validate gold SQL — that's the job of the slow
dataset-health test in tests/slow/.
"""

from __future__ import annotations

import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

from evalforge.data.schema import EvalExample


def _data_root() -> Path:
    return Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data")).resolve()


def _load_dev(
    *,
    dataset_name: str,
    dev_json: Path,
    db_root: Path,
    sql_field: str,
    evidence_field: str | None,
    difficulty_default: str,
) -> list[EvalExample]:
    if not dev_json.exists():
        raise FileNotFoundError(
            f"{dataset_name} dev set not found at {dev_json}. "
            f"Run scripts/download_data.py {dataset_name} to fetch it."
        )

    raw = json.loads(dev_json.read_text())
    seq_per_db: dict[str, int] = defaultdict(int)
    examples: list[EvalExample] = []

    for idx, entry in enumerate(raw):
        db_id = entry.get("db_id")
        question = (entry.get("question") or "").strip()
        gold_sql = (entry.get(sql_field) or "").strip()
        difficulty = entry.get("difficulty") or difficulty_default
        evidence = entry.get(evidence_field) if evidence_field else None

        if not db_id:
            warnings.warn(
                f"{dataset_name} example {idx}: missing db_id; skipping",
                stacklevel=2,
            )
            continue
        if not gold_sql:
            warnings.warn(
                f"{dataset_name} example {idx} ({db_id}): empty gold SQL; skipping",
                stacklevel=2,
            )
            continue
        if not question:
            warnings.warn(
                f"{dataset_name} example {idx} ({db_id}): empty question; skipping",
                stacklevel=2,
            )
            continue

        db_path = db_root / db_id / f"{db_id}.sqlite"
        if not db_path.exists():
            warnings.warn(
                f"{dataset_name} example {idx} ({db_id}): db file missing at {db_path}; skipping",
                stacklevel=2,
            )
            continue

        seq_per_db[db_id] += 1
        seq = seq_per_db[db_id]
        ex_id = f"{dataset_name}_{db_id}_{seq:04d}"
        examples.append(
            EvalExample(
                id=ex_id,
                question=question,
                db_id=db_id,
                gold_sql=gold_sql,
                difficulty=str(difficulty),
                dataset_name=dataset_name,  # type: ignore[arg-type]
                evidence=evidence,
                db_path=db_path,
            )
        )

    examples.sort(key=lambda e: e.id)
    return examples


def load_spider_dev() -> list[EvalExample]:
    root = _data_root()
    return _load_dev(
        dataset_name="spider",
        dev_json=root / "spider" / "dev.json",
        db_root=root / "spider" / "database",
        sql_field="query",
        evidence_field=None,
        difficulty_default="unknown",
    )


def load_bird_dev() -> list[EvalExample]:
    root = _data_root()
    return _load_dev(
        dataset_name="bird",
        dev_json=root / "bird" / "dev" / "dev.json",
        db_root=root / "bird" / "dev" / "dev_databases",
        sql_field="SQL",
        evidence_field="evidence",
        difficulty_default="unknown",
    )
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/data/test_loaders.py -q`
Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/data/loaders.py tests/unit/data/test_loaders.py
git commit -m "feat(data): load_spider_dev happy path with deterministic IDs"
```

---

## Task 11: Spider loader edge cases (missing root, missing DB file, empty SQL)

**Files:**
- Modify: `tests/unit/data/test_loaders.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/data/test_loaders.py`:

```python
@pytest.mark.fast
def test_load_spider_dev_raises_when_root_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # tmp_path is empty — no spider/ subdir.
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.raises(FileNotFoundError) as exc_info:
        load_spider_dev()

    msg = str(exc_info.value)
    assert "spider" in msg
    assert "download_data" in msg


@pytest.mark.fast
def test_load_spider_dev_skips_examples_with_missing_db_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    # Sabotage: rewrite dev.json to point one entry at a nonexistent db_id.
    dev_json = tmp_path / "spider" / "dev.json"
    data = json.loads(dev_json.read_text())
    data[0]["db_id"] = "ghost_db"
    dev_json.write_text(json.dumps(data))
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.warns(UserWarning, match="db file missing"):
        examples = load_spider_dev()

    assert len(examples) == 2  # one was skipped
    assert all(e.db_id == "tiny" for e in examples)


@pytest.mark.fast
def test_load_spider_dev_skips_examples_with_empty_gold_sql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    dev_json = tmp_path / "spider" / "dev.json"
    data = json.loads(dev_json.read_text())
    data[0]["query"] = "   "
    dev_json.write_text(json.dumps(data))
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.warns(UserWarning, match="empty gold SQL"):
        examples = load_spider_dev()

    assert len(examples) == 2
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/data/test_loaders.py -q`
Expected: `6 passed` (the loader from Task 10 already implements these paths; these tests are coverage).

If any of the three new tests fail, adjust `_load_dev` in `src/evalforge/data/loaders.py` so the warnings + skips match the test expectations.

- [ ] **Step 3: Commit**

```bash
git add tests/unit/data/test_loaders.py
git commit -m "test(data): cover Spider loader edge cases (missing root, missing db, empty SQL)"
```

---

## Task 12: `load_bird_dev` (with `evidence`)

**Files:**
- Modify: `tests/unit/data/test_loaders.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/unit/data/test_loaders.py`:

```python
@pytest.mark.fast
def test_load_bird_dev_returns_three_typed_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_bird(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_bird_dev()

    assert len(examples) == 3
    assert {e.dataset_name for e in examples} == {"bird"}
    assert all(e.evidence and e.evidence.strip() for e in examples), \
        "BIRD examples should populate evidence"


@pytest.mark.fast
def test_load_bird_dev_id_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

    _materialize_bird(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    for e in load_bird_dev():
        assert re.fullmatch(r"bird_[a-z0-9_]+_\d{4}", e.id), f"bad id: {e.id}"


@pytest.mark.fast
def test_load_bird_dev_raises_when_root_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.raises(FileNotFoundError) as exc_info:
        load_bird_dev()

    assert "bird" in str(exc_info.value)
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/data/test_loaders.py -q`
Expected: `9 passed` (the BIRD loader was implemented in Task 10; these tests just exercise it).

- [ ] **Step 3: Commit**

```bash
git add tests/unit/data/test_loaders.py
git commit -m "test(data): cover load_bird_dev including evidence field"
```

---

## Task 13: Re-export the public API from `evalforge.data`

**Files:**
- Modify: `src/evalforge/data/__init__.py`

- [ ] **Step 1: Replace `__init__.py` with explicit re-exports**

Open `src/evalforge/data/__init__.py` and replace its contents with:

```python
"""Typed dataset loaders and SQLite schema introspection."""

from evalforge.data.loaders import load_bird_dev, load_spider_dev
from evalforge.data.schema import Column, EvalExample, SchemaIntrospector

__all__ = [
    "Column",
    "EvalExample",
    "SchemaIntrospector",
    "load_bird_dev",
    "load_spider_dev",
]
```

- [ ] **Step 2: Verify imports**

Run: `uv run python -c "from evalforge.data import Column, EvalExample, SchemaIntrospector, load_bird_dev, load_spider_dev; print('ok')"`
Expected: prints `ok`.

Run: `uv run pytest -m fast -q`
Expected: 34 (Phase 1) + 20 (schema) + 9 (loaders) = `63 passed`.

- [ ] **Step 3: Commit**

```bash
git add src/evalforge/data/__init__.py
git commit -m "feat(data): re-export public API from evalforge.data"
```

---

## Task 14: Download CLI scaffolding + Spider subcommand (idempotent + gated-error path)

**Files:**
- Create: `scripts/download_data.py`
- Create: `tests/unit/scripts/test_download_cli.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/scripts/test_download_cli.py`:

```python
"""Smoke tests for scripts/download_data.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner


@pytest.mark.fast
def test_cli_help_runs() -> None:
    from scripts.download_data import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "spider" in result.output
    assert "bird" in result.output


@pytest.mark.fast
def test_spider_subcommand_help_runs() -> None:
    from scripts.download_data import cli

    result = CliRunner().invoke(cli, ["spider", "--help"])
    assert result.exit_code == 0
    assert "--data-root" in result.output


@pytest.mark.fast
def test_spider_skips_when_already_present(tmp_path: Path) -> None:
    from scripts.download_data import cli

    # Lay out the canonical "already present" structure.
    target = tmp_path / "spider"
    (target / "database" / "tiny").mkdir(parents=True)
    (target / "database" / "tiny" / "tiny.sqlite").write_bytes(b"placeholder")
    (target / "dev.json").write_text("[]")

    result = CliRunner().invoke(cli, ["spider", "--data-root", str(tmp_path)])
    assert result.exit_code == 0
    assert "already present" in result.output.lower()


@pytest.mark.fast
def test_bird_subcommand_prints_manual_instructions(tmp_path: Path) -> None:
    from scripts.download_data import cli

    result = CliRunner().invoke(cli, ["bird", "--data-root", str(tmp_path)])
    # BIRD is manual-only when data is absent; exits non-zero with instructions.
    assert result.exit_code == 1
    assert "bird-bench.github.io" in result.output.lower()


@pytest.mark.fast
def test_bird_skips_when_already_present(tmp_path: Path) -> None:
    from scripts.download_data import cli

    target = tmp_path / "bird" / "dev"
    (target / "dev_databases" / "tiny").mkdir(parents=True)
    (target / "dev_databases" / "tiny" / "tiny.sqlite").write_bytes(b"placeholder")
    (target / "dev.json").write_text("[]")

    result = CliRunner().invoke(cli, ["bird", "--data-root", str(tmp_path)])
    assert result.exit_code == 0
    assert "already present" in result.output.lower()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/unit/scripts/test_download_cli.py -q`
Expected: 5 failures (`ModuleNotFoundError: No module named 'scripts.download_data'`).

- [ ] **Step 3: Write the CLI**

Create `scripts/download_data.py`:

```python
"""Fetch Spider and BIRD dev sets into ``$EVALFORGE_DATA_ROOT``.

Usage:
    uv run python scripts/download_data.py spider [--data-root PATH]
    uv run python scripts/download_data.py bird   [--data-root PATH]

Spider is fetched from HuggingFace (``xlangai/spider``); on auth errors the
script prints precise login instructions and exits non-zero. BIRD is
distributed as a direct ZIP from https://bird-bench.github.io/ and is not
auto-downloaded — the ``bird`` subcommand prints instructions and exits
non-zero so the user can install it manually. Both subcommands are
idempotent: re-running after a successful install prints
``already present`` and exits 0.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click


_SPIDER_REPO_CANDIDATES = ["xlangai/spider"]
_GATED_INSTRUCTIONS = (
    "Spider is gated on HuggingFace.\n"
    "  1. Visit https://huggingface.co/datasets/xlangai/spider and accept the terms.\n"
    "  2. Run `huggingface-cli login` (or set HF_TOKEN in your environment).\n"
    "  3. Re-run this script."
)
_BIRD_INSTRUCTIONS = (
    "BIRD is not on HuggingFace and is not auto-downloaded.\n"
    "  1. Download dev.zip from https://bird-bench.github.io/.\n"
    "  2. Unzip into {target}/dev/ so you have:\n"
    "       {target}/dev/dev.json\n"
    "       {target}/dev/dev_databases/<db_id>/<db_id>.sqlite\n"
    "  3. Re-run this script to verify, then `dvc add {target}` to track it."
)


def _default_root() -> Path:
    return Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data"))


def _spider_already_present(target: Path) -> bool:
    dev_json = target / "dev.json"
    db_dir = target / "database"
    if not dev_json.exists() or not db_dir.exists():
        return False
    return any(db_dir.glob("*/*.sqlite"))


def _bird_already_present(target: Path) -> bool:
    dev_json = target / "dev" / "dev.json"
    db_dir = target / "dev" / "dev_databases"
    if not dev_json.exists() or not db_dir.exists():
        return False
    return any(db_dir.glob("*/*.sqlite"))


@click.group()
def cli() -> None:
    """Download Spider/BIRD dev sets for evalforge."""


@cli.command()
@click.option(
    "--data-root",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Override $EVALFORGE_DATA_ROOT (default ./data).",
)
def spider(data_root: Path | None) -> None:
    """Fetch the Spider dev set from HuggingFace."""
    root = (data_root or _default_root()).resolve()
    target = root / "spider"
    if _spider_already_present(target):
        click.echo(f"Spider already present at {target}; skipping.")
        return

    target.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import (
            GatedRepoError,
            RepositoryNotFoundError,
        )
    except ImportError:  # pragma: no cover - declared in pyproject
        click.echo("huggingface_hub is not installed; run `uv sync`.", err=True)
        sys.exit(1)

    last_error: Exception | None = None
    for repo_id in _SPIDER_REPO_CANDIDATES:
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(target),
            )
            click.echo(f"Done. Recommended next step: dvc add {target}")
            return
        except (GatedRepoError, RepositoryNotFoundError) as e:
            last_error = e
            continue

    click.echo(_GATED_INSTRUCTIONS, err=True)
    if last_error is not None:
        click.echo(f"(underlying error: {type(last_error).__name__})", err=True)
    sys.exit(1)


@cli.command()
@click.option(
    "--data-root",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Override $EVALFORGE_DATA_ROOT (default ./data).",
)
def bird(data_root: Path | None) -> None:
    """Print manual install instructions for the BIRD dev set."""
    root = (data_root or _default_root()).resolve()
    target = root / "bird"
    if _bird_already_present(target):
        click.echo(f"BIRD already present at {target}; skipping.")
        return

    click.echo(_BIRD_INSTRUCTIONS.format(target=target))
    sys.exit(1)


if __name__ == "__main__":
    cli()
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/scripts/test_download_cli.py -q`
Expected: `5 passed`.

- [ ] **Step 5: Verify the script also runs as a real script**

Run: `uv run python scripts/download_data.py --help`
Expected: prints help text including `spider` and `bird`.

- [ ] **Step 6: Commit**

```bash
git add scripts/download_data.py tests/unit/scripts/test_download_cli.py
git commit -m "feat(scripts): download_data CLI for Spider (HF) and BIRD (manual)"
```

---

## Task 15: Slow dataset health test (cross-phase integration)

**Files:**
- Create: `tests/slow/test_dataset_health.py`

- [ ] **Step 1: Write the test**

Create `tests/slow/test_dataset_health.py`:

```python
"""@pytest.mark.slow integration: every gold SQL parses + executes.

This is the first cross-phase integration test. It uses Phase-1's
``execute()`` against 50 randomly-sampled examples from each dataset
and asserts none of them errors. Run on demand:

    uv run pytest -m slow

The whole module is skipped if ``$EVALFORGE_DATA_ROOT/<dataset>/dev.json``
is absent.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest

from evalforge.data.loaders import load_bird_dev, load_spider_dev
from evalforge.execution import execute


def _data_root() -> Path:
    return Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data")).resolve()


_SPIDER_PRESENT = (_data_root() / "spider" / "dev.json").exists()
_BIRD_PRESENT = (_data_root() / "bird" / "dev" / "dev.json").exists()

_SAMPLE_SIZE = 50
_TIMEOUT_S = 10.0


@pytest.mark.slow
@pytest.mark.skipif(not _SPIDER_PRESENT, reason="Spider not installed")
def test_spider_gold_queries_execute() -> None:
    examples = load_spider_dev()
    sample = random.Random(42).sample(examples, min(_SAMPLE_SIZE, len(examples)))
    failures: list[tuple[str, str]] = []
    for ex in sample:
        result = execute(ex.db_path, ex.gold_sql, timeout_s=_TIMEOUT_S)
        if result.error is not None:
            failures.append((ex.id, result.error))
    assert not failures, (
        f"{len(failures)}/{len(sample)} Spider gold queries failed; "
        f"first 5: {failures[:5]}"
    )


@pytest.mark.slow
@pytest.mark.skipif(not _BIRD_PRESENT, reason="BIRD not installed")
def test_bird_gold_queries_execute() -> None:
    examples = load_bird_dev()
    sample = random.Random(42).sample(examples, min(_SAMPLE_SIZE, len(examples)))
    failures: list[tuple[str, str]] = []
    for ex in sample:
        result = execute(ex.db_path, ex.gold_sql, timeout_s=_TIMEOUT_S)
        if result.error is not None:
            failures.append((ex.id, result.error))
    assert not failures, (
        f"{len(failures)}/{len(sample)} BIRD gold queries failed; "
        f"first 5: {failures[:5]}"
    )
```

- [ ] **Step 2: Verify the slow tests are NOT collected by the fast suite**

Run: `uv run pytest -m fast -q`
Expected: `68 passed` (no new fast tests; module-level skipif keeps slow tests out of the fast run regardless).

- [ ] **Step 3: Verify the slow tests are skipped when data is absent**

Run: `uv run pytest -m slow -q tests/slow/test_dataset_health.py`
Expected: `2 skipped` (because `EVALFORGE_DATA_ROOT/spider` and `.../bird` are absent in CI). If you have datasets installed locally, both should pass instead.

- [ ] **Step 4: Commit**

```bash
git add tests/slow/test_dataset_health.py
git commit -m "test(data): slow dataset-health integration test using Phase-1 execute()"
```

---

## Task 16: Coverage gate, ruff polish, CHANGELOG entry

**Files:**
- Modify: `CHANGELOG.md`

- [ ] **Step 1: Run ruff format and check**

Run:
```bash
uv run ruff format src/evalforge/data scripts tests/unit/data tests/unit/scripts tests/slow tests/fixtures/build_tiny_db.py
uv run ruff check src/evalforge/data scripts tests/unit/data tests/unit/scripts tests/slow tests/fixtures/build_tiny_db.py
```
Expected: format reports nothing to change; check reports `All checks passed!`. Fix any issues in place and re-run until clean.

- [ ] **Step 2: Verify coverage**

Run:
```bash
uv run pytest -m fast \
  --cov=src/evalforge/data \
  --cov-report=term-missing \
  tests/unit/data tests/unit/scripts
```
Expected: line+branch coverage on `src/evalforge/data/schema.py` and `src/evalforge/data/loaders.py` ≥ 90%. If a defensive `except`/`if` path is uncovered, leave it but note it in the commit message.

- [ ] **Step 3: Append the CHANGELOG entry**

Open `CHANGELOG.md` and add to the `## [Unreleased]` section (creating it if missing). Below any existing `### Added` lines, append:

```markdown
- Phase 2 — Dataset loading: `EvalExample` Pydantic model, `SchemaIntrospector` with byte-stable `CREATE TABLE` rendering via the sqlite3 stdlib, `load_spider_dev()` / `load_bird_dev()` resolving `$EVALFORGE_DATA_ROOT`, and a `scripts/download_data.py` CLI that fetches Spider via HuggingFace and prints manual BIRD instructions.
- Slow cross-phase integration test (`tests/slow/test_dataset_health.py`) that runs 50 sampled gold queries from each dataset through Phase-1 `execute()`.
```

In the `### Dependencies` subsection (creating it if missing), add:

```markdown
- Added `huggingface_hub>=0.20`.
```

- [ ] **Step 4: Final full-suite check**

Run: `uv run pytest -m fast -q`
Expected: `68 passed` in well under 10s.

- [ ] **Step 5: Commit**

```bash
git add CHANGELOG.md
git commit -m "docs: changelog entry for Phase-2 dataset loading"
```

---

## Verification

Before marking this plan complete:

- [ ] `uv run pytest -m fast -q` is green and finishes in < 10s.
- [ ] `uv run pytest -m slow -q` is green when Spider+BIRD are installed; module-level-skips otherwise.
- [ ] `uv run ruff check src tests scripts` is clean.
- [ ] `uv run ruff format --check src tests scripts` is clean.
- [ ] Line+branch coverage on `src/evalforge/data/schema.py` and `src/evalforge/data/loaders.py` ≥ 90%.
- [ ] `tests/fixtures/tiny.sqlite` exists and is < 32 KB.
- [ ] `python scripts/download_data.py --help`, `... spider --help`, `... bird --help` all run with exit code 0.
- [ ] `from evalforge.data import Column, EvalExample, SchemaIntrospector, load_bird_dev, load_spider_dev` works.
- [ ] `git log --oneline` shows tidy Conventional Commits, one per task.

When all checks hold, the phase is complete per `CLAUDE.md` § "Definition of Done".

---

## Self-Review (against the spec)

- **Spec §3 file layout:** All files in §3 map to tasks (1, 2, 3–8, 9, 10, 13, 14, 15). Done.
- **Spec §4 EvalExample contract:** Task 3 implements every field + frozen config; Task 10 enforces dynamic invariants in the loader (non-empty SQL/question, db_path exists).
- **Spec §5 SchemaIntrospector:** Task 4 (list_tables + ctor + from_example), Task 5 (list_columns), Task 6 (list_foreign_keys), Task 7 (create_table_ddl), Task 8 (from_example test). Done.
- **Spec §6 loaders:** Task 10 (Spider happy path), Task 11 (Spider edge cases), Task 12 (BIRD). Sorted-by-id, id format, FileNotFoundError, missing-file warn-and-skip, empty-SQL warn-and-skip — all covered.
- **Spec §7 download script:** Task 14. CLI structure, idempotent skip, gated-error path, BIRD manual instructions, dvc hint — all covered.
- **Spec §8 test plan:** Tasks 3–8 (schema), 10–12 (loaders), 14 (CLI), 15 (slow). Property tests are not part of Phase 2 (the spec did not request them); reflexivity/etc. live in Phase 1.
- **Spec §9 dependency adds:** Task 1.
- **Spec §11 DoD:** Task 16 verifies it.
- **Placeholder scan:** No "TBD" / "implement later" / "fill in details" in any code or step. Each step contains the actual file content or command.
- **Type consistency:** `EvalExample`, `Column`, `SchemaIntrospector`, `load_spider_dev`, `load_bird_dev`, `cli`, `_load_dev`, `_data_root`, `_spider_already_present`, `_bird_already_present` — names and signatures match across tasks.
