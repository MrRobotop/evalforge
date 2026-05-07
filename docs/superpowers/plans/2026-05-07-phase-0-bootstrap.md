# Phase 0 — Repository Bootstrap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up a clean, fully-tooled `evalforge` Python repo so every later phase has consistent linting, testing, dependency management, and CI hygiene to build on.

**Architecture:** Single-package layout under `src/evalforge/` with the directory tree from `CLAUDE.md`. `uv` manages the virtual env and lockfile. `pyproject.toml` is the single source of truth for build metadata, ruff, and pytest configuration. `pre-commit` enforces formatting on every commit. One smoke test (`tests/unit/test_smoke.py`) verifies the package imports and exposes `__version__`.

**Tech Stack:** Python 3.11+, `uv` (package manager), `pydantic` + `pydantic-settings` (data contracts), `litellm` (model gateway), `duckdb` (SQL sandbox), `mlflow` (tracking), `streamlit` (dashboard), `scipy`/`numpy`/`pandas`/`statsmodels` (stats), `click` + `rich` (CLI), `tenacity` (retry), `diskcache` (caching). Dev: `pytest`, `pytest-asyncio`, `pytest-cov`, `hypothesis`, `ruff`, `pre-commit`, `mypy`.

---

## File Structure

Files created in this phase (all at repo root unless noted):

| Path | Purpose |
|---|---|
| `.gitignore` | Ignore `.env`, caches, MLflow runs, datasets, local Claude settings. |
| `.env.example` | Template for API keys + tracking URI. |
| `.pre-commit-config.yaml` | ruff-format, ruff lint, EOF fixer, trailing whitespace. |
| `pyproject.toml` | Project metadata, deps, build, ruff & pytest config. |
| `README.md` | Stub with badges and one-paragraph description. |
| `CHANGELOG.md` | Keep-a-Changelog format, v0.0.1 entry. |
| `src/evalforge/__init__.py` | Exports `__version__ = "0.0.1"`. |
| `src/evalforge/{config,execution,adapters,data,metrics,judges,runner,stats,reporting}/__init__.py` | Empty subpackages from CLAUDE.md layout. |
| `tests/__init__.py`, `tests/unit/__init__.py` | Empty. |
| `tests/unit/test_smoke.py` | Imports the package, asserts `__version__` exists. Marked `@pytest.mark.fast`. |
| `data/README.md` | Placeholder explaining DVC/download flow (filled in Phase 2). |
| `data/adversarial/.gitkeep` | Reserved for Phase 6. |
| `configs/default.yaml` | Empty placeholder so directory is committed. |
| `notebooks/analysis/.gitkeep` | Reserved for later. |

Directories that are referenced in CLAUDE.md but only fully populated by later phases get a `.gitkeep` so the layout matches expectation from day one without forcing empty Python packages where none belong yet.

---

## Task 1: Initialize git and uv project skeleton

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`

- [ ] **Step 1: Initialize git in the project root**

```bash
cd "/Users/rish/Desktop/AI Projects/evalforge"
git init -b main
```

Expected: `Initialized empty Git repository`. The `.git` directory exists.

- [ ] **Step 2: Write `pyproject.toml` with project metadata, build system, runtime deps, dev dep group, ruff config, and pytest config**

Single file. Full content shown in Task 2 below — write it once, complete.

- [ ] **Step 3: Write `.gitignore`**

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
.eggs/
build/
dist/

# Virtual env / uv
.venv/
.python-version

# Env / secrets
.env
.env.*
!.env.example

# Test / coverage
.pytest_cache/
.coverage
.coverage.*
htmlcov/
.mypy_cache/
.ruff_cache/

# Project artifacts
mlruns/
results/
.cache/

# Datasets (managed by DVC or download script)
data/spider/
data/bird/

# OS / editor
.DS_Store
*.swp
.idea/
.vscode/

# Claude Code per-machine settings (only the project-shared ones are committed)
.claude/settings.local.json
```

---

## Task 2: Author `pyproject.toml`

**Files:**
- Create: `pyproject.toml`

- [ ] **Step 1: Write the file**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "evalforge"
version = "0.0.1"
description = "A multi-method LLM evaluation harness for text-to-SQL."
readme = "README.md"
requires-python = ">=3.11"
license = { text = "MIT" }
authors = [{ name = "Rishabh Patil", email = "rishabhashokpatil@gmail.com" }]
keywords = ["llm", "evaluation", "text-to-sql", "benchmarking", "mlops"]
classifiers = [
    "Development Status :: 2 - Pre-Alpha",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]
dependencies = [
    "pydantic>=2.6",
    "pydantic-settings>=2.2",
    "litellm>=1.40",
    "duckdb>=1.0",
    "mlflow>=2.12",
    "streamlit>=1.34",
    "scipy>=1.13",
    "numpy>=1.26",
    "pandas>=2.2",
    "statsmodels>=0.14",
    "click>=8.1",
    "rich>=13.7",
    "tenacity>=8.3",
    "diskcache>=5.6",
    "pyyaml>=6.0",
]

[project.urls]
Homepage = "https://github.com/rishabhpatil/evalforge"

[dependency-groups]
dev = [
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
    "pytest-cov>=5.0",
    "hypothesis>=6.100",
    "ruff>=0.5",
    "pre-commit>=3.7",
    "mypy>=1.10",
]

[tool.hatch.build.targets.wheel]
packages = ["src/evalforge"]

[tool.ruff]
line-length = 100
target-version = "py311"
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "F", "I", "N", "B", "UP", "S", "RUF"]
ignore = []

[tool.ruff.lint.per-file-ignores]
# Tests use assert (S101) and may use hardcoded test data flagged as secrets (S105/S106).
# Scripts may use subprocess and other "production" patterns more loosely.
"tests/**/*" = ["S101", "S105", "S106", "S311"]
"scripts/**/*" = ["S101"]

[tool.ruff.lint.isort]
known-first-party = ["evalforge"]

[tool.pytest.ini_options]
minversion = "8.0"
testpaths = ["tests"]
addopts = "-m 'fast and not integration' --strict-markers -ra"
markers = [
    "fast: fast unit tests, run by default and in pre-commit (<10s total).",
    "integration: tests that hit real APIs, run in CI with secrets.",
    "slow: tests requiring datasets or expensive compute, run on demand.",
]
asyncio_mode = "auto"

[tool.coverage.run]
branch = true
source = ["src/evalforge"]

[tool.coverage.report]
show_missing = true
skip_covered = false

[tool.mypy]
python_version = "3.11"
strict = false
warn_unused_ignores = true
warn_return_any = true
ignore_missing_imports = true
```

- [ ] **Step 2: Commit nothing yet** — we'll batch the bootstrap into one commit at the end.

---

## Task 3: Create the source-tree layout

**Files:**
- Create: empty `__init__.py` files for every Python subpackage.
- Create: `.gitkeep` files for non-package directories that need to be tracked.

- [ ] **Step 1: Create the directory tree and package markers**

```bash
cd "/Users/rish/Desktop/AI Projects/evalforge"
mkdir -p src/evalforge/{execution,adapters,data,metrics,judges,runner,stats,reporting}
mkdir -p tests/{unit,integration,property}
mkdir -p configs/experiments
mkdir -p data/adversarial
mkdir -p notebooks/analysis
mkdir -p scripts

touch src/evalforge/__init__.py
for sub in execution adapters data metrics judges runner stats reporting; do
  touch "src/evalforge/$sub/__init__.py"
done
touch tests/__init__.py tests/unit/__init__.py tests/integration/__init__.py tests/property/__init__.py
touch data/adversarial/.gitkeep notebooks/analysis/.gitkeep configs/experiments/.gitkeep
```

Expected: every subpackage has an `__init__.py`; every non-package tracked dir has a `.gitkeep`.

- [ ] **Step 2: Verify**

```bash
find src/evalforge tests configs data/adversarial notebooks scripts -type f | sort
```

Expected output includes `src/evalforge/__init__.py` and one `__init__.py` per subpackage.

---

## Task 4: Create the package version

**Files:**
- Modify: `src/evalforge/__init__.py`

- [ ] **Step 1: Write the package init**

```python
"""evalforge — a multi-method LLM evaluation harness for text-to-SQL."""

__version__ = "0.0.1"

__all__ = ["__version__"]
```

---

## Task 5: Write the smoke test (TDD: RED then GREEN)

**Files:**
- Create: `tests/unit/test_smoke.py`

- [ ] **Step 1: Write the failing test first**

```python
"""Smoke test: the package imports and exposes a version string."""

import pytest


@pytest.mark.fast
def test_package_imports_and_has_version() -> None:
    import evalforge

    assert hasattr(evalforge, "__version__"), "evalforge must expose __version__"
    assert isinstance(evalforge.__version__, str)
    assert evalforge.__version__.count(".") >= 2, (
        f"version must be semver-like, got {evalforge.__version__!r}"
    )
```

- [ ] **Step 2: Verify the test would have failed before Task 4 was applied**

The test was technically written *after* `__init__.py` exists with `__version__`, so it should pass on first run. The TDD discipline still holds: the assertion is concrete and not tautological — it would fail if `__version__` were missing or not a dotted string. (For richer subsystems in later phases, we'll write tests *before* implementation.)

- [ ] **Step 3: Run it post-`uv sync` (executed in Task 10)**

Expected: `1 passed`.

---

## Task 6: Configure pre-commit

**Files:**
- Create: `.pre-commit-config.yaml`

- [ ] **Step 1: Write the config**

```yaml
# Run: uv run pre-commit run --all-files
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.7.4
    hooks:
      - id: ruff-format
      - id: ruff
        args: [--fix, --exit-non-zero-on-fix]
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v5.0.0
    hooks:
      - id: end-of-file-fixer
      - id: trailing-whitespace
      - id: check-yaml
      - id: check-toml
      - id: check-added-large-files
        args: [--maxkb=1024]
```

The `check-added-large-files` hook enforces CLAUDE.md hard rule #5 ("never commit data files >1 MB").

---

## Task 7: Environment template

**Files:**
- Create: `.env.example`

- [ ] **Step 1: Write the template**

```dotenv
# Copy to .env and fill in. .env is gitignored.

# Closed-source models
OPENAI_API_KEY=
ANTHROPIC_API_KEY=

# Open-weights via hosted provider (optional)
GROQ_API_KEY=

# Local model server (optional)
OLLAMA_BASE_URL=http://localhost:11434

# MLflow tracking — local file backend by default
MLFLOW_TRACKING_URI=./mlruns
```

---

## Task 8: README stub

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write the stub**

```markdown
# evalforge

[![CI](https://github.com/rishabhpatil/evalforge/actions/workflows/tests.yml/badge.svg)](https://github.com/rishabhpatil/evalforge/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

> A multi-method LLM evaluation harness for text-to-SQL — execution accuracy, calibrated LLM-as-judge, bootstrapped confidence intervals, cost/latency Pareto curves, and CI-integrated regression detection.

## What this is

Most LLM eval projects you see are notebooks with one accuracy number. `evalforge` is built like an internal tool a serious LLMOps team would actually use: reproducible, statistically honest, extensible to other domains, and integrated with CI so quality regressions are caught on every PR.

The flagship benchmark is text-to-SQL on Spider and BIRD. The components — dataset loaders, model adapters, metrics, judges, runner, reporter — are designed so a second domain (RAG, code-gen, tool-use) can be plugged in without rewriting the harness.

**Status:** Phase 0 — repository scaffold only. See `CHANGELOG.md` for what's landed; see `Prompts.md` for the build roadmap.

## Quickstart

```bash
git clone https://github.com/rishabhpatil/evalforge.git
cd evalforge
uv sync
cp .env.example .env  # fill in the keys you have; the harness skips models without one
uv run pytest -m fast
```

## License

MIT. See `LICENSE` (added in a later phase).
```

---

## Task 9: CHANGELOG

**Files:**
- Create: `CHANGELOG.md`

- [ ] **Step 1: Write the file**

```markdown
# Changelog

All notable changes to this project will be documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.0.1] — 2026-05-07

### Added
- Project scaffold: `pyproject.toml` with runtime + dev dependency groups managed by `uv`.
- Repository layout under `src/evalforge/` matching `CLAUDE.md`.
- ruff (format + lint) configured with line-length 100 and rule set `E,F,I,N,B,UP,S,RUF`.
- pytest configured with markers `fast`, `integration`, `slow`; default selection `fast and not integration`.
- pre-commit hooks: ruff-format, ruff lint, end-of-file-fixer, trailing-whitespace, large-file guard (1 MB).
- `.env.example` documenting required API keys.
- `.gitignore` covering `.env`, `mlruns/`, `results/`, `.cache/`, dataset directories.
- Smoke test asserting `evalforge.__version__` is a semver-shaped string.
- README stub with CI/license/Python badges.
```

---

## Task 10: data/README.md placeholder

**Files:**
- Create: `data/README.md`

- [ ] **Step 1: Write the placeholder**

```markdown
# data/

This directory holds evaluation datasets. The Spider and BIRD dev sets are too large to commit and are managed via DVC or a download script (added in Phase 2).

## Layout

- `spider/` — Spider dev set + SQLite databases. **Not committed.** Fetch via `scripts/download_data.py` (Phase 2).
- `bird/` — BIRD dev set. **Not committed.** Fetch via `scripts/download_data.py` (Phase 2).
- `adversarial/` — Hand-curated adversarial examples. **Committed** (~40 examples, JSONL, ≪1 MB).
- `calibration/` — Human-labeled calibration set for judge agreement (Phase 5). **Committed.**

## Reproducing

Until Phase 2 lands, this directory only has the placeholder structure. After Phase 2:

```bash
uv run python scripts/download_data.py
```

is idempotent — safe to re-run.
```

---

## Task 11: Sync, install hooks, and run verification gates

**Files:** none (this task only runs commands).

- [ ] **Step 1: Resolve and install dependencies**

```bash
cd "/Users/rish/Desktop/AI Projects/evalforge"
uv sync
```

Expected: `uv.lock` is created; `.venv/` exists; install completes without resolver errors.

- [ ] **Step 2: Install pre-commit git hooks (so `git commit` triggers them on the first commit)**

```bash
uv run pre-commit install
```

Expected: `pre-commit installed at .git/hooks/pre-commit`.

- [ ] **Step 3: Run pre-commit across all files**

```bash
uv run pre-commit run --all-files
```

Expected: every hook passes. The first run downloads hook envs — slower but still <90s. If `ruff-format` rewrites files, re-run once and ensure the second run is clean.

- [ ] **Step 4: Run the smoke test**

```bash
uv run pytest -m fast
```

Expected: `1 passed`.

- [ ] **Step 5: Sanity-check ruff directly**

```bash
uv run ruff check .
uv run ruff format --check .
```

Expected: both clean.

---

## Task 12: First commit

**Files:** all of the above.

- [ ] **Step 1: Stage and commit**

```bash
cd "/Users/rish/Desktop/AI Projects/evalforge"
git add -A
git status
git commit -m "chore: bootstrap project scaffold"
```

Pre-commit hooks run again on staged files — they should pass cleanly. Conventional Commits format per CLAUDE.md.

- [ ] **Step 2: Confirm**

```bash
git log --oneline
```

Expected: one commit `chore: bootstrap project scaffold` on `main`.

---

## Acceptance Checklist (Phase 0 Definition of Done)

- [ ] `uv sync` succeeds and `uv.lock` is committed.
- [ ] `uv run pre-commit run --all-files` is clean.
- [ ] `uv run pytest -m fast` reports `1 passed`.
- [ ] `git log` shows exactly one commit on `main`: `chore: bootstrap project scaffold`.
- [ ] `CHANGELOG.md` has the v0.0.1 entry.
- [ ] No file in the commit is >1 MB.
- [ ] No secrets in any committed file (verified by inspection of `.env.example`).
