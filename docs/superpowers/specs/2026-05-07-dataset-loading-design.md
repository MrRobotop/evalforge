# Dataset Loading — Design

**Status:** Approved 2026-05-07
**Owner:** Rishabh Patil
**Phase:** 2 of evalforge
**Depends on:** Phase 1 (`src/evalforge/execution/`) — the slow integration test reuses `execute()`.

---

## 1. Problem & Goals

Phase 1 gave us `execute()` and a result comparator but nothing to feed them. Phase 2 produces typed `EvalExample` objects from the canonical Spider and BIRD dev sets, plus a `SchemaIntrospector` that renders byte-stable `CREATE TABLE` text for prompts.

The success criteria are:

1. `load_spider_dev()` and `load_bird_dev()` return `list[EvalExample]` from disk, deterministically.
2. `SchemaIntrospector(db_path).create_table_ddl()` produces the same string on every call for the same DB.
3. A `scripts/download_data.py` CLI fetches Spider via HuggingFace Hub, verifies checksums, and prints the `dvc add` follow-up. BIRD's canonical distribution lives outside HF, so the script prints precise manual instructions and exits non-zero.
4. A `@pytest.mark.slow` test executes 50 sampled gold queries from each dataset against their shipped DBs (using Phase-1 `execute()`) and asserts none error. Skipped if data is absent.

The execution layer remains the only DuckDB user; Phase 2 uses `sqlite3` from the stdlib for introspection.

---

## 2. Locked Decisions

| Decision | Choice | Rationale |
|---|---|---|
| `EvalExample.difficulty` type | `str` (source vocabulary preserved) | Spider uses `{easy, medium, hard, extra}`, BIRD uses `{simple, moderate, challenging}`. Lossless storage; the eventual stratifier maps to bins per dataset. |
| `schema_text` rendering | `CREATE TABLE` statements built from introspection (not raw `sqlite_master`) | Standard Spider-paper format and byte-stable across datasets and our own fixtures. |
| Where `schema_text` lives | On `SchemaIntrospector`, **not** on `EvalExample` | Pydantic models doing filesystem I/O on attribute access surprises serializers and mocks. Explicit is cheap. |
| Dataset root resolution | `os.environ.get("EVALFORGE_DATA_ROOT", "./data")` | Single env var, plays well with CI matrices and per-dev layouts. |
| Spider acquisition | `huggingface_hub.snapshot_download(...)` with explicit gating handling | Authoritative source. On `GatedRepoError` / 401 / 403, print precise login instructions and exit non-zero. |
| BIRD acquisition | Manual instructions only | BIRD's canonical distribution is a direct ZIP from the BIRD-bench site, not HF. Auto-download adds fragility for one-time use. |
| Introspection backend | `sqlite3` stdlib | Read-only metadata. No need for DuckDB's interrupt/types/extensions in this phase. |
| Schema rendering ordering | Tables alphabetical by name; columns in declared order | Determinism over fidelity to Spider's whitespace. |
| Inconsistent BIRD examples (missing DB file) | Skip with `warnings.warn`; do not raise | Reality: dev splits have shipped with mismatched files. Refusing to load is a worse failure mode than logging. |

---

## 3. Module Layout

```
src/evalforge/data/
  __init__.py        (modify) — re-export the public API
  schema.py          (create) — EvalExample, Column, SchemaIntrospector
  loaders.py         (create) — load_spider_dev, load_bird_dev

scripts/
  download_data.py   (create) — Click CLI for Spider HF download + BIRD instructions

tests/
  fixtures/
    tiny.sqlite                (create) — 3-table SQLite, < 16 KB
    tiny_spider_dev.json       (create) — 3 Spider-shaped examples targeting `tiny`
    tiny_bird_dev.json         (create) — 3 BIRD-shaped examples targeting `tiny`
  unit/data/
    __init__.py                (create) — package marker
    test_schema.py             (create)
    test_loaders.py            (create)
  slow/
    __init__.py                (create) — package marker
    test_dataset_health.py     (create) — `@pytest.mark.slow`
```

**Modifications outside `src/evalforge/data/`:**

- `pyproject.toml` — add `huggingface_hub>=0.20` to runtime deps.
- `.env.example` — add `HF_TOKEN=`.
- `CHANGELOG.md` — append `[Unreleased]` entry.

---

## 4. `EvalExample` — Public Contract

```python
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


class EvalExample(BaseModel):
    """One question-and-gold-SQL pair from a benchmark dataset."""
    id: str                                # globally unique: "{dataset}_{db_id}_{seq}"
    question: str
    db_id: str
    gold_sql: str
    difficulty: str                        # source vocabulary preserved
    dataset_name: Literal["spider", "bird"]
    evidence: str | None = None            # BIRD-only hint
    db_path: Path                          # absolute path to the SQLite file

    model_config = ConfigDict(frozen=True)
```

**Invariants enforced by the loader (not by Pydantic):**

- `id` is unique within the returned list.
- `db_path.exists()` and `db_path.is_file()`.
- `gold_sql.strip()` is non-empty.
- `question.strip()` is non-empty.

Pydantic enforces only static shape; dynamic invariants live in the loader so loaders can warn-and-skip instead of crashing on bad upstream data.

---

## 5. `SchemaIntrospector` — Public Contract

```python
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Column:
    name: str
    type: str            # raw declared type, e.g. "INTEGER", "VARCHAR(255)"
    nullable: bool
    primary_key: bool


class SchemaIntrospector:
    def __init__(self, db_path: Path | str) -> None: ...

    @classmethod
    def from_example(cls, example: EvalExample) -> "SchemaIntrospector": ...

    def list_tables(self) -> list[str]:
        """User tables only (no `sqlite_*`); alphabetical."""

    def list_columns(self, table: str) -> list[Column]:
        """Columns in declared order. Uses `PRAGMA table_info`."""

    def list_foreign_keys(self, table: str) -> list[tuple[str, str, str]]:
        """Returns (column, ref_table, ref_column). Uses `PRAGMA foreign_key_list`."""

    def create_table_ddl(self) -> str:
        """Render every user table as `CREATE TABLE ...;`. Stable ordering:
        alphabetical by table name; columns in declared order; foreign keys
        as table-level `FOREIGN KEY (col) REFERENCES tbl(refcol)` clauses.
        Tables separated by one blank line. Trailing newline.
        """
```

**Implementation notes:**

- Each call opens a fresh sqlite3 connection in read-only mode (`mode=ro&immutable=1` URI), runs the queries, closes. No connection caching at this layer.
- `create_table_ddl()` builds output from the structured queries above, not from `sqlite_master.sql`. This is the source of byte-stability.
- Quoted identifiers: each table and column name is wrapped in double quotes (`"users"`) to preserve case and accept reserved words.

**Out of scope here:**

- View introspection (Spider/BIRD ship none; revisit if a future dataset uses them).
- CHECK / DEFAULT / UNIQUE constraints (not needed for prompt generation).
- Index definitions.

---

## 6. Loaders

```python
def load_spider_dev() -> list[EvalExample]: ...
def load_bird_dev()  -> list[EvalExample]: ...
```

Both share the algorithm:

1. `root = Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data")).resolve()`
2. Compute the canonical paths:
   - **Spider:** `dev_json = root / "spider" / "dev.json"`, `db_root = root / "spider" / "database"`.
   - **BIRD:** `dev_json = root / "bird" / "dev" / "dev.json"`, `db_root = root / "bird" / "dev" / "dev_databases"`.
3. If `dev_json` does not exist: raise `FileNotFoundError` with a message naming the missing path and pointing to `scripts/download_data.py`.
4. Parse with `json.loads(dev_json.read_text())`.
5. For each entry (in source order, but tracked with a `seq` counter scoped to `db_id`):
   - Resolve `db_path = db_root / db_id / f"{db_id}.sqlite"`.
   - If `not db_path.exists()`: emit `warnings.warn(f"{dataset_name} example {idx}: db file missing for {db_id}")` and skip.
   - If `gold_sql.strip()` or `question.strip()` is empty: warn and skip.
   - Construct `EvalExample(...)`.
6. Sort by `id` for determinism (`id` is `f"{dataset}_{db_id}_{seq:04d}"`).
7. Return.

**Field mapping:**

| `EvalExample` field | Spider source | BIRD source |
|---|---|---|
| `question` | `entry["question"]` | `entry["question"]` |
| `db_id` | `entry["db_id"]` | `entry["db_id"]` |
| `gold_sql` | `entry["query"]` | `entry["SQL"]` |
| `difficulty` | `entry.get("difficulty") or "unknown"` (Spider dev *includes* it; older snapshots may not) | `entry["difficulty"]` |
| `evidence` | `None` | `entry.get("evidence")` |

`id` format: `f"{dataset_name}_{db_id}_{seq:04d}"` where `seq` is a 4-digit zero-padded counter scoped to `(dataset_name, db_id)`. This makes IDs sort the way they were authored within each DB and guarantees uniqueness across datasets.

---

## 7. Download Script — `scripts/download_data.py`

CLI structure:

```
python scripts/download_data.py spider [--data-root PATH]
python scripts/download_data.py bird   [--data-root PATH]
```

Built with `click` (already a runtime dep). `--data-root` defaults to `EVALFORGE_DATA_ROOT` and then to `./data`.

### `spider` subcommand

1. Compute `target = data_root / "spider"`.
2. If `(target / "dev.json").exists()` and at least one `*.sqlite` exists under `target / "database"`: print `"Spider already present at {target}; skipping."` and exit 0.
3. Otherwise:
   ```python
   from huggingface_hub import snapshot_download
   from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

   try:
       snapshot_download(
           repo_id="xlangai/spider",   # confirmed during implementation; fallback list documented in code
           repo_type="dataset",
           local_dir=str(target),
       )
   except (GatedRepoError, RepositoryNotFoundError) as e:
       click.echo(_GATED_INSTRUCTIONS, err=True)
       sys.exit(1)
   ```
4. Verify SHA-256 of `target / "dev.json"` against a checksum string baked into the script (`_SPIDER_DEV_JSON_SHA256`).
5. Print: `Done. Recommended: dvc add {target}` and exit 0.

The repo path `xlangai/spider` is the current canonical mirror; if `huggingface_hub` returns `RepositoryNotFoundError`, the implementation may add a small fallback list (one or two known mirrors) before printing the gated-instructions block. The fallback list lives in code, not config — easier to keep current.

### `bird` subcommand

BIRD's canonical distribution lives at `https://bird-bench.github.io/`. Auto-download is fragile (URLs have rotated and ZIPs nest deeply). The subcommand:

1. Computes `target = data_root / "bird"`.
2. If already present: print and exit 0.
3. Otherwise prints precise manual instructions:
   ```
   BIRD is not on HuggingFace. To install:
     1. Download dev.zip from https://bird-bench.github.io/
     2. Unzip into {target}/dev/   so you have:
        {target}/dev/dev.json
        {target}/dev/dev_databases/<db_id>/<db_id>.sqlite
     3. Re-run this script to verify checksums, or run:
        dvc add {target}
   ```
   and exits 1.
4. If invoked again after manual install, verify SHA-256 and print the dvc hint.

### Idempotency

Both subcommands are idempotent: re-running a successful invocation prints "already present; skipping" and exits 0. Re-running after a partial download verifies what's there and proceeds only with what's missing.

---

## 8. Test Plan

### `tests/fixtures/tiny.sqlite`

Built once by a small generator script that lives in the test (so the binary is reproducible). 3 user tables:

- `users(id INTEGER PK, name TEXT NOT NULL, age INTEGER)`
- `products(sku TEXT PK, label TEXT, price REAL)`
- `orders(id INTEGER PK, user_id INTEGER NOT NULL, sku TEXT NOT NULL, FOREIGN KEY(user_id) REFERENCES users(id), FOREIGN KEY(sku) REFERENCES products(sku))`

A handful of rows in each. The fixture is generated *and committed* to `tests/fixtures/tiny.sqlite` so tests are offline. Total file size < 32 KB (well under the project's 1 MB limit; the DoD enforces this).

### `tests/fixtures/tiny_spider_dev.json` and `tiny_bird_dev.json`

Three example entries each, all targeting `tiny`. Spider entries use Spider's exact JSON keys (`db_id`, `question`, `query`, `difficulty`); BIRD entries use BIRD's keys (`db_id`, `question`, `SQL`, `difficulty`, `evidence`).

### `tests/unit/data/test_schema.py` — `@pytest.mark.fast`

Each test in its own function. Uses `tests/fixtures/tiny.sqlite`.

- `test_eval_example_round_trip` — `model_validate(model_dump(...))` returns equal model.
- `test_eval_example_rejects_unknown_dataset_name` — Pydantic raises ValidationError for `dataset_name="bogus"`.
- `test_introspector_lists_user_tables_alphabetical` — returns `["orders", "products", "users"]`.
- `test_introspector_excludes_sqlite_internal_tables` — even after creating an internal table, `list_tables()` filters it.
- `test_introspector_columns_include_pk_and_nullable_flags`
- `test_introspector_lists_foreign_keys` — returns expected `(column, ref_table, ref_column)` triples for `orders`.
- `test_create_table_ddl_is_stable_across_calls` — call twice; assert byte-identical.
- `test_create_table_ddl_alphabetical_table_order`
- `test_create_table_ddl_quotes_identifiers` — output includes `"users"` etc.
- `test_introspector_from_example` — round-trip via `SchemaIntrospector.from_example(ex)`.

### `tests/unit/data/test_loaders.py` — `@pytest.mark.fast`

Uses `tmp_path` + `monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))` plus a helper that lays out the canonical Spider or BIRD directory structure inside `tmp_path` (copying the JSON fixture and symlinking — or copying — `tiny.sqlite` to the right per-`db_id` location).

- `test_load_spider_dev_returns_typed_examples` — list length 3, all `isinstance(EvalExample)`, ids unique.
- `test_load_spider_dev_id_format` — every id matches `r"spider_[a-z0-9_]+_\d{4}"`.
- `test_load_spider_dev_db_paths_exist`
- `test_load_spider_dev_raises_when_root_missing` — `EVALFORGE_DATA_ROOT` points to a path with no `spider/` subdir → `FileNotFoundError`.
- `test_load_spider_dev_skips_examples_with_missing_db_file` — set `EVALFORGE_DATA_ROOT` to a layout where one of the 3 db files is absent; assert returned list has length 2 and a warning was emitted (use `pytest.warns(UserWarning)`).
- `test_load_spider_dev_skips_examples_with_empty_gold_sql` — fixture entry with empty `query`; warned and skipped.
- BIRD analogues: `test_load_bird_dev_returns_typed_examples`, `test_load_bird_dev_evidence_populated`, `test_load_bird_dev_id_format`, equivalent skip/raise tests.
- `test_loader_results_are_sorted_by_id` — call twice; assert identical order.

### `tests/slow/test_dataset_health.py` — `@pytest.mark.slow`

Skipped at module-level if `Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data")) / "spider" / "dev.json"` does not exist (and analogous BIRD path).

```python
@pytest.mark.slow
def test_50_random_spider_gold_queries_execute() -> None:
    examples = load_spider_dev()
    sample = random.Random(42).sample(examples, 50)
    failures = []
    for ex in sample:
        result = execute(ex.db_path, ex.gold_sql, timeout_s=10.0)
        if result.error is not None:
            failures.append((ex.id, result.error))
    assert not failures, f"{len(failures)} gold SQL failures: {failures[:5]}"
```

Same for BIRD.

The slow test is the first cross-phase integration check: a regression in Phase-1 `execute()` that breaks on real Spider DDL surfaces here before any model ever runs.

---

## 9. Dependency Additions

`pyproject.toml`:

```toml
dependencies = [
    ...
    "huggingface_hub>=0.20",
    ...
]
```

`.env.example`:

```env
# Optional: HuggingFace token for gated datasets (Spider).
HF_TOKEN=
```

No new dev deps.

---

## 10. Out of Scope (Phase 2)

- View / index introspection.
- BIRD auto-download.
- Streaming or chunked loading (dev sets are < 5 MB JSON each).
- Stratified samplers (live in Phase 7).
- Schema text caching (introspector is fast; recompute on each call).
- Schema serialization formats other than CREATE TABLE.
- Auto-running `dvc add` (we print the command).
- Pydantic settings module (`config.py`) — single env var doesn't justify it yet.
- `schema_text` as a model property — explicitly deferred per §2 deviation.

---

## 11. Definition of Done

- [ ] `uv run pytest -m fast tests/unit/data` is green.
- [ ] `uv run pytest -m slow` passes locally when Spider/BIRD are on disk; module-level-skips otherwise.
- [ ] `ruff check` and `ruff format --check` clean across `src/evalforge/data`, `scripts/`, and the new tests.
- [ ] Coverage on `schema.py` and `loaders.py` ≥ 90% line+branch.
- [ ] `scripts/download_data.py spider --help` runs without error.
- [ ] `tests/fixtures/tiny.sqlite` is committed and < 32 KB.
- [ ] `CHANGELOG.md` updated in `[Unreleased]`.
- [ ] No file > 1 MB committed.
