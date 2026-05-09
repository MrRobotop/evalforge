# Contributing to evalforge

Short, opinionated guide for the people who will actually push code.

## Setup

```bash
uv sync                 # one-shot dependency install
uv run pre-commit install  # ruff + format + EOF on every commit
uv run pytest -m fast   # should be green
```

Python 3.11+; `uv` is the only required tool besides git.

## What lives where

- `src/evalforge/` — the harness. Modules are split by responsibility
  (execution sandbox, adapters, data, metrics, judges, runner, stats,
  reporting). Cross-module data shapes are pydantic models.
- `tests/unit/` — every public function has a unit test; many have a
  property test under `tests/property/`. Marked `pytest -m fast`.
- `tests/integration/` — real network/API calls; require `.env`.
- `tests/slow/` — dataset health checks; skipped by default.
- `configs/experiments/` — one YAML per reproducible run. PRs that
  change defaults should ship a config showing the new number.
- `baselines/` — the regression gate's reference JSONLs.
- `scripts/` — one-off CLI utilities (data downloads, fixture
  builders, calibration harnesses). Click-based when interactive.

## Pull request checklist

1. `uv run ruff check src tests scripts` is clean.
2. `uv run ruff format --check src tests scripts` is clean.
3. `uv run pytest -m fast` passes.
4. New code has unit tests; new metrics also have property tests.
5. METHODOLOGY.md or README.md is updated when behavior changes.
6. CHANGELOG.md gets a one-line entry under `## [Unreleased]`.

## CI behavior

Two workflows run on every PR:

- **`tests.yml`** — lint + fast unit suite. Has to be green to merge.
- **`eval-regression.yml`** — runs the regression gate against the
  committed baseline (`baselines/ci_smoke.jsonl`) and posts a verdict
  comment. The gate exits 1 (and the merge blocks) if any model
  regresses past the threshold *and* the paired test rejects "no
  change" at alpha. Defaults: threshold = -0.02 (2 pp drop), alpha = 0.05.

If your PR legitimately should change accuracy (e.g. a prompt edit
that's expected to improve it):

1. Run the candidate eval locally on the same config the CI uses.
2. Inspect the per-model diff in the dashboard's Regression Tracker
   page (`make dashboard`).
3. After the PR merges to main, promote the new candidate as the
   baseline:

```bash
uv run evalforge update-baseline \
    --from results/ci_smoke.jsonl \
    --to baselines/ci_smoke.jsonl
```

`update-baseline` validates the source has at least one row before
copying — an empty file would silently disable the gate.

## Style

- Type hints everywhere; `from __future__ import annotations` at the
  top of every module.
- Pydantic v2 models for any data crossing module boundaries; mutable
  fields only when explicitly needed (most are `ConfigDict(frozen=True)`).
- No bare `except`; catch the narrowest exception that means what you
  mean.
- Comments explain *why*, not *what*. Don't paraphrase the code.
- Tests are documentation: name them after the property they assert.

## Reporting bugs

Open an issue with:

- The exact `evalforge run` command (or test invocation) you ran.
- The config YAML used (paste it inline).
- The full error / stderr output.
- Whether the failure is deterministic (does it reproduce after
  `evalforge run` with the same `--seed`?).

## License

MIT. By contributing you agree your contribution is licensed the
same way.
