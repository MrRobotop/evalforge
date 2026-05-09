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

## Extending the harness

The eval primitives are designed so a new dataset, metric, or judge
is a small, contained change. Each section below names the exact
file(s), the contract you implement, and the test you must add.

### Adding a new dataset

A "dataset" is anything that loads a list of `EvalExample` rows.
Each example needs an `id`, a `db_id`, a `question`, a `gold_sql`,
and a path to the SQLite database the SQL runs against. The
contract lives in `src/evalforge/data/schema.py`.

1. Create `src/evalforge/data/<name>.py` with a `load_<name>_dev()`
   (or analogous) function returning `list[EvalExample]`. Resolve
   paths relative to `EVALFORGE_DATA_ROOT` so reproductions don't
   depend on absolute paths.
2. Wire it in `src/evalforge/runner/orchestrator.py::load_examples`:
   add a branch matching `config.dataset == "<name>"` that returns
   `_UniformExample` rows. Keep the dataset_name string consistent
   with the config field — the dashboard's Drill Down page filters
   by it.
3. Add a fetch entry in `scripts/download_data.py` (or document the
   manual fetch path in `data/README.md`). Anything > 1 MB goes
   through DVC, never `git add`.
4. Tests:
   - `tests/unit/data/test_<name>_loader.py` — schema validation,
     duplicate-ID rejection, $EVALFORGE_DATA_ROOT resolution.
   - `tests/slow/test_<name>_health.py` — a sampled health check
     that runs each gold query through `execution.sandbox.execute`
     and asserts they all produce a result.

The orchestrator should not know anything dataset-specific; if you
find yourself adding `if config.dataset == "<name>"` branches
outside `load_examples`, that's a code smell.

### Adding a new metric

A metric is a class that implements the `Metric` protocol in
`src/evalforge/metrics/base.py`:

```python
class Metric(Protocol):
    name: str
    def score(self, *, gold_sql: str, predicted_sql: str,
              db_path: Path, **ctx: object) -> MetricResult: ...
```

Every metric returns a `MetricResult` with a `score: float` (0..1
or unbounded; the dashboard auto-detects), a `details: dict[str, Any]`
for diagnostic fields the metric wants surfaced (failure class,
canonical forms, per-clause F1), and the metric's `name`.

1. Implement the metric in `src/evalforge/metrics/<name>.py`.
2. Register it in `src/evalforge/runner/orchestrator.py::_METRIC_REGISTRY`
   so configs can name it via `metrics: [<name>]`.
3. **Reflexivity & symmetry properties** are required:
   - Reflexive: `score(g, g)` ≥ score on any non-equal prediction.
   - Symmetric (when applicable): the metric agrees on order
     swaps where the metric semantics permit.
   Add a property test under `tests/property/test_metrics_properties.py`.
4. If the metric is binary (score ∈ {0.0, 1.0}), add it to
   `is_binary_metric()` in `src/evalforge/reporting/data.py` so
   the regression gate picks the right paired test (McNemar vs
   bootstrap).
5. METHODOLOGY.md gets a new subsection under `## Metrics` — what
   it measures, how it differs from EA / ESM / Component, and at
   least one known limitation. The verification appendix gets a
   row pointing at your new test.

### Adding a new judge

A judge is a class that implements `Judge` in
`src/evalforge/judges/base.py`:

```python
class Judge(ABC):
    judge_id: str
    async def evaluate(self, *, question: str, gold_sql: str,
                       predicted_sql: str, **ctx: object) -> JudgeVerdict: ...
```

`JudgeVerdict` carries a `correct: bool | None` (None = abstain),
a `confidence: float | None`, and a `rationale: str`. The
*abstain-or-classify* contract is non-negotiable: a judge that
guesses when uncertain is worse than one that abstains.

1. Implement the judge in `src/evalforge/judges/<name>_judge.py`.
   Most judges will subclass `LLMJudge` and just supply a new
   prompt template.
2. New prompt templates go in `src/evalforge/judges/prompts.py`
   under a versioned key (`<name>.v1`). Bump the version on every
   prompt edit; old versions stay so historical runs are still
   interpretable.
3. **Calibration is mandatory.** Run
   `scripts/run_judge_calibration.py --judge <id>` against the
   committed calibration set to produce a Cohen's kappa vs human
   gold. If kappa < 0.4, the judge is too noisy to ship as a
   metric — fix the prompt or drop the judge.
4. Tests:
   - `tests/unit/judges/test_<name>_judge.py` — defensive parsing
     (the judge handles malformed JSON, partial responses, etc.)
     and abstention semantics.
   - The calibration script's output JSONL gets committed under
     `tests/fixtures/calibration_<name>.jsonl` so the kappa is
     reproducible.
5. The `Judge Calibration` dashboard page picks the new judge up
   automatically (it iterates over `judge_id`s in the results
   JSONL); no UI work needed.

A judge's calibration kappa is part of its identity — quote both
together in METHODOLOGY.md and the README's calibration table.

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
