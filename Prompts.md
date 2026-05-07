# Prompts.md

Sequential prompts to build `evalforge` from empty directory to portfolio-ready project. Each prompt is self-contained and can be pasted directly into Claude Code. **Read `prompts-readme.md` first** for usage, ordering rules, and how to recover from failed phases.

Each phase follows the Superpowers cycle: **brainstorm → plan → execute → verify**. Don't skip the brainstorm step on the substantive phases — that's where the design errors get caught cheaply.

---

## Phase 0 — Repository Bootstrap

**Goal:** Project scaffold, tooling, Superpowers installed, CLAUDE.md in place, smoke-tested.

**Skills to invoke:** `writing-plans`, `verification-before-completion`. (Skip brainstorming for this phase — the plan is fixed.)

**Prompt:**

```
We're building a project called `evalforge` — a multi-method LLM evaluation harness for text-to-SQL. The CLAUDE.md in the repo root has the full context; read it before starting.

Goal for this session: bootstrap the repository.

Use the writing-plans skill to produce a task list that includes:
1. Initialize git repo and Python project with `uv` (Python 3.11+), pyproject.toml with metadata.
2. Create the directory layout from CLAUDE.md (empty __init__.py files where needed).
3. Add dev dependencies: pytest, pytest-asyncio, pytest-cov, hypothesis, ruff, pre-commit, mypy.
4. Add runtime dependencies: pydantic, pydantic-settings, litellm, duckdb, mlflow, streamlit, scipy, numpy, pandas, statsmodels, click, rich, tenacity, diskcache.
5. Configure ruff (line-length 100, target py311, select=E,F,I,N,B,UP,S,RUF; per-file ignores for tests).
6. Configure pytest with markers: fast, integration, slow. Default selection: -m "fast and not integration".
7. Configure pre-commit with ruff-format, ruff-check, end-of-file-fixer, trailing-whitespace.
8. Create .env.example (OPENAI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY, MLFLOW_TRACKING_URI=./mlruns) and .gitignore (.env, mlruns/, results/, .cache/, data/spider/, data/bird/).
9. Create a stub README.md with badges (CI, license MIT, python 3.11+) and a "What this is" paragraph.
10. Create CHANGELOG.md (Keep a Changelog format) with v0.0.1 = "Bootstrap".
11. Add a smoke test: `tests/unit/test_smoke.py` that imports `evalforge` and asserts `__version__` exists. Add `__version__ = "0.0.1"` to `src/evalforge/__init__.py`.
12. Verify: `uv sync`, `pre-commit run --all-files`, `pytest -m fast` all pass.

After the plan is approved, execute it. Do not skip the verification step.
```

**Acceptance:**
- `uv sync` succeeds.
- `pre-commit run --all-files` is clean.
- `pytest -m fast` reports 1 passed.
- First commit on `main`: `chore: bootstrap project scaffold`.

---

## Phase 1 — SQL Execution Sandbox

**Goal:** A safe, deterministic SQL executor that runs Spider/BIRD-style queries and a result-equivalence comparator that handles ordering, type coercion, and NULLs correctly.

**Skills to invoke:** `brainstorming`, `writing-plans`, `test-driven-development`.

**Prompt:**

```
Create a feature branch with `using-git-worktrees`, then start with `/superpowers:brainstorm`.

Brainstorm the SQL execution sandbox:
- Backend: DuckDB in-process. Spider databases ship as SQLite files; we attach them to DuckDB read-only.
- Inputs: db_id, predicted SQL, gold SQL, optional timeout (default 5s).
- Outputs: a `QueryResult` dataclass with rows (sorted canonically), column names, row count, error (if any), and execution time.
- Result equivalence (`compare.py`): two queries are equivalent iff their result sets are equal as multisets after canonical sorting and type coercion. The comparator must handle:
  - Float comparison with relative tolerance (1e-6).
  - NULL vs missing column.
  - String case sensitivity (configurable; default case-sensitive).
  - Order-by-aware comparison: if the gold query has ORDER BY, order matters; otherwise, it doesn't.

Edge cases to discuss before coding:
- Predicted SQL that returns extra columns.
- Predicted SQL that succeeds but returns wrong types.
- Predicted SQL that times out or raises (must not crash the runner).
- Empty result sets on both sides (equivalent), one side empty (not equivalent).
- Aggregate queries returning a single row.

After brainstorm, use `writing-plans` to break this into 2–5 minute TDD tasks. Each task: write a failing test, then minimum code to pass.

Required tests:
- Identical queries are equivalent.
- Same data in different row order is equivalent (when no ORDER BY).
- Same data in different column order is NOT equivalent (column names matter).
- Float tolerance respected.
- Timeout returns a QueryResult with error set, not an exception.
- Malformed SQL returns a QueryResult with error set.
- Property test (hypothesis): for any list of rows, comparing it against itself is always equivalent.

Files to create:
- src/evalforge/execution/sandbox.py
- src/evalforge/execution/compare.py
- tests/unit/execution/test_sandbox.py
- tests/unit/execution/test_compare.py
- tests/property/test_compare_properties.py

Verify before claiming done: `pytest -m fast tests/unit/execution tests/property` is green, coverage on these files >95%.
```

**Acceptance:**
- 100% of unit tests green.
- Property tests run 100+ examples without failure.
- `compare.py` documents the equivalence relation in its module docstring.

**Common pitfalls:**
- Don't use `==` on pandas DataFrames for equivalence; it returns elementwise booleans. Build an explicit comparator.
- Don't catch all exceptions blindly in the sandbox; catch `duckdb.Error`, `TimeoutError`, and let unexpected ones propagate (they're bugs).

---

## Phase 2 — Dataset Loading

**Goal:** Spider and BIRD dev sets loaded into typed Pydantic objects, downloadable via a script, schema introspection working.

**Skills to invoke:** `brainstorming`, `writing-plans`, `test-driven-development`.

**Prompt:**

```
Brainstorm with `/superpowers:brainstorm`:
- Spider: ~1k dev examples, each with question, db_id, gold SQL, difficulty (easy/medium/hard/extra). The dataset ships with SQLite databases per db_id.
- BIRD: ~1.5k dev examples, includes "evidence" (hints) and is harder.
- We need: a loader that returns a list of typed `EvalExample` objects, plus a way to read the schema for a given db_id (table names, column names, types) so we can construct prompts.

Define the Pydantic schema for `EvalExample`: id, question, db_id, gold_sql, difficulty, dataset_name, evidence (optional), schema_text (lazy property — populated on access).

Write a download script `scripts/download_data.py` that:
- Fetches Spider dev set (yale-lily/spider on HuggingFace; document the manual step if HF gating applies).
- Fetches BIRD dev set.
- Verifies SHA256 checksums.
- Is idempotent (skips if already downloaded).
- Prints the data DVC `dvc add` command at the end so the user can version it.

Write `src/evalforge/data/loaders.py` with `load_spider_dev()` and `load_bird_dev()` returning `list[EvalExample]`. Write `src/evalforge/data/schema.py` with a `SchemaIntrospector` that reads table+column metadata from the SQLite databases via DuckDB.

Tests:
- `test_loader_spider`: skipped if data not present; otherwise loads, asserts >900 examples, asserts each has non-empty question and gold_sql.
- `test_loader_bird`: same shape, skipped if data not present.
- `test_schema_introspector`: uses a small fixture SQLite db committed to tests/fixtures/, verifies tables and columns are extracted correctly.
- Property test: every loaded example's gold_sql executes successfully against its db_id (run on a sampled 50 examples, marked `@pytest.mark.slow`).

Verify: `pytest -m fast` passes; `pytest -m slow` passes when data is present.
```

**Acceptance:**
- Loaders return typed objects.
- Schema introspector works on the fixture and on a real Spider DB.
- Download script is idempotent.

---

## Phase 3 — Model Adapter Layer

**Goal:** A unified async interface for calling any model (closed or open-weights) with retry, cost tracking, and disk-backed caching.

**Skills to invoke:** `brainstorming`, `writing-plans`, `test-driven-development`.

**Prompt:**

```
Brainstorm:
- Abstract base `ModelAdapter` with an async `complete(prompt: str, *, temperature: float = 0.0, max_tokens: int = 1024, seed: int | None = None) -> ModelResponse`.
- `ModelResponse`: text, input_tokens, output_tokens, cost_usd, latency_ms, model_id, cached (bool), raw (the underlying response, opaque).
- One concrete adapter: `LiteLLMAdapter`. It wraps `litellm.acompletion` and supports any model litellm supports.
- Retry policy: `tenacity` with exponential backoff, 5 attempts, only on transient errors (rate limit, timeout, 5xx). Non-retryable errors propagate.
- Concurrency control: per-provider semaphore (e.g., 8 concurrent OpenAI calls, 4 for Anthropic — configurable).
- Caching: `diskcache` keyed on `sha256(model_id, prompt, temperature, max_tokens, seed)`. Cache hit returns the stored ModelResponse with `cached=True` and `cost_usd=0.0` (already paid).

Design the cost calculation: pull token costs from a YAML file `src/evalforge/adapters/pricing.yaml` (input/output $ per 1M tokens for each model_id). Document that this is the user's responsibility to keep current.

Tests (using `respx` or by stubbing `litellm.acompletion` with monkeypatch — no real network in unit tests):
- Successful call returns a populated `ModelResponse`.
- Cache hit on second identical call (same key, no real call made).
- Retry on transient error, success on second attempt.
- Cost is computed correctly from token counts and pricing.yaml.
- Concurrency semaphore caps in-flight calls.
- An integration test (`@pytest.mark.integration`) makes one real API call to a cheap model (e.g., gpt-4o-mini or claude-haiku) and asserts the response is non-empty. Skipped without API key.

Files:
- src/evalforge/adapters/base.py
- src/evalforge/adapters/litellm_adapter.py
- src/evalforge/adapters/pricing.yaml
- src/evalforge/runner/cache.py
- tests/unit/adapters/...
- tests/integration/test_litellm_real.py

Verify: `pytest -m fast` clean, integration test passes manually with a key.
```

**Acceptance:**
- Cache cuts repeated-call latency to <10ms.
- Retry logic covered by tests with mocked transient failures.
- Pricing YAML documented and dated.

---

## Phase 4 — Programmatic Metrics

**Goal:** Execution accuracy, exact set match, and component matching, all with property tests.

**Skills to invoke:** `brainstorming`, `writing-plans`, `test-driven-development`.

**Prompt:**

```
Brainstorm with the user:
- Execution Accuracy (EA): predicted SQL is correct iff its result set is equivalent to the gold SQL's result set (using the comparator from Phase 1). This is the headline metric.
- Exact Set Match (ESM, the Spider-original metric): syntactic equivalence after canonicalization (lowercasing, alias normalization, clause sorting). Less robust but standard.
- Component Matching: per-clause F1 (SELECT, WHERE, GROUP BY, ORDER BY, etc.). Useful for diagnosis.

Each metric is a callable: `metric(predicted_sql: str, gold_sql: str, db_id: str) -> MetricResult` where `MetricResult` is `(score: float in [0,1], details: dict)`.

Write tests first (RED):
- EA: gold === predicted ⇒ 1.0; predicted that returns wrong rows ⇒ 0.0; predicted that errors ⇒ 0.0 with details.error populated.
- ESM: case insensitive, alias-insensitive, clause-order-insensitive within SELECT. Trivial syntactic differences are still 1.0.
- Component matching: SELECT clause F1 on a known example.
- Property tests: for any (predicted, gold) pair where predicted == gold, EA == 1.0 and ESM == 1.0.

Implement (GREEN), then refactor for clarity.

Document a known limitation in METHODOLOGY.md (create the file): EA is not perfect — there are queries with multiple correct answers that differ in column order, and we treat those as wrong unless we can prove equivalence cheaply. We accept that and report it.

Files:
- src/evalforge/metrics/execution.py
- src/evalforge/metrics/exact_match.py
- src/evalforge/metrics/component.py
- src/evalforge/metrics/base.py (defines MetricResult)
- tests/unit/metrics/...
- METHODOLOGY.md (start it)

Verify: `pytest -m fast` clean, coverage >95% on metrics/.
```

**Acceptance:**
- All three metrics implemented with tests.
- METHODOLOGY.md has a "Metrics" section explaining EA, ESM, component matching, and their limitations.

---

## Phase 5 — LLM-as-Judge with Calibration

**Goal:** A trustworthy LLM judge with documented agreement against human labels.

**Skills to invoke:** `brainstorming`, `writing-plans`, `test-driven-development`.

**Prompt:**

```
This phase is the differentiator. Most LLM-judge implementations skip calibration. We won't.

Brainstorm:
- We use the LLM judge for what programmatic metrics can't measure: explanation quality (when the model is asked to explain its SQL), and semantic correctness in cases where EA fails due to legitimate ambiguity (rare).
- We hand-label a small calibration set (~50 examples, 30 minutes of human work) with binary "is this SQL semantically correct?" labels. The script `scripts/build_calibration_set.py` samples 50 examples from Spider dev, presents them to the user via CLI, and saves labels to `data/calibration/spider_50.jsonl`.
- We then run the LLM judge on this calibration set and compute: accuracy vs human, Cohen's kappa, false-positive rate, false-negative rate.
- We try at least 3 judge prompt variants (zero-shot, with rubric, with few-shot examples) and pick the best by kappa.
- We try at least 2 judge models (e.g., gpt-4o, claude-sonnet) and report a multi-judge ensemble (majority vote) vs single judges.

Design:
- `src/evalforge/judges/base.py`: abstract `Judge` with async `judge(example, prediction) -> JudgeVerdict`.
- `src/evalforge/judges/prompts.py`: versioned prompt templates with semver-style version strings.
- `src/evalforge/judges/llm_judge.py`: concrete LLM judge using a ModelAdapter.
- `src/evalforge/judges/ensemble.py`: majority-vote ensemble.
- `src/evalforge/metrics/agreement.py`: Cohen's kappa, Krippendorff's alpha, percent agreement.

Write the calibration script with `click` + `rich` for a nice CLI. The user runs it once, labels 50 examples, and the labels go to disk.

Tests:
- Unit: judge prompt formatting is correct.
- Unit: ensemble correctly does majority vote on synthetic verdicts.
- Unit: kappa calculation matches `sklearn.metrics.cohen_kappa_score` on synthetic data.
- Integration (manual, not in CI): run judge on calibration set, store report in `results/judge_calibration_<date>.html`.

The output of this phase: a calibration report that goes into the README. The report shows kappa for each judge config and recommends one. If kappa < 0.6 for the best config, that's a finding — document it honestly and discuss why.

Files:
- src/evalforge/judges/...
- src/evalforge/metrics/agreement.py
- scripts/build_calibration_set.py
- scripts/run_judge_calibration.py
- data/calibration/.gitkeep (the labels file is committed; the work is the value)
- METHODOLOGY.md updated with judge methodology and calibration results

Verify: unit tests pass; calibration report is produced and added to results/.
```

**Acceptance:**
- Calibration set exists with 50 labeled examples.
- Calibration report exists with kappa values.
- Best judge config documented in METHODOLOGY.md.

---

## Phase 6 — Adversarial Test Generation

**Goal:** A small but high-signal set of adversarial examples that real-world models commonly fail.

**Skills to invoke:** `brainstorming`, `writing-plans`.

**Prompt:**

```
Brainstorm categories of adversarial tests for text-to-SQL:
- Schema name perturbations: rename a column to something the model is likely to misread (e.g., `customer_id` → `cust_id`).
- Lexical traps: questions that include words that look like aggregates or columns but aren't.
- Ambiguous quantifiers: "the top customer" — top by what? Force the model to ask, or pick the wrong column.
- Implicit joins required: question doesn't name the joining table.
- NULL semantics: questions that distinguish "no rows" from "all NULL".
- Date arithmetic: "last full quarter" relative to a reference date.
- Negation: "customers who never ordered X".

We want ~40 hand-crafted adversarial examples across these categories, drawing on Spider's existing schemas (no new schemas needed). Each example: question, db_id, gold_sql, category, difficulty, rationale.

Process:
1. The agent drafts 5 candidate examples per category.
2. The user reviews them in a CLI tool (`scripts/review_adversarial.py`) and accepts/rejects each.
3. Accepted examples go to `data/adversarial/spider_adversarial.jsonl`. This file IS committed.
4. Every accepted example's gold_sql is verified to execute correctly against the Spider DB. Examples that fail this check are auto-rejected.

Files:
- scripts/draft_adversarial.py (uses an LLM to draft candidates given a category and a schema)
- scripts/review_adversarial.py (CLI accept/reject loop)
- data/adversarial/spider_adversarial.jsonl
- src/evalforge/data/adversarial.py (loader for the adversarial set)
- tests/unit/data/test_adversarial_loader.py

This phase produces a dataset, not code. The deliverable is the file. Don't over-engineer.

Verify: `data/adversarial/spider_adversarial.jsonl` has ≥40 entries, all gold_sqls execute, the loader works.
```

**Acceptance:**
- ≥40 reviewed adversarial examples committed.
- All gold queries execute successfully.

---

## Phase 7 — Eval Orchestration

**Goal:** A CLI that runs an experiment end-to-end: dataset × models × metrics → MLflow run.

**Skills to invoke:** `brainstorming`, `writing-plans`, `test-driven-development`.

**Prompt:**

```
Brainstorm the orchestrator:
- Input: a YAML config (configs/experiments/<name>.yaml) specifying dataset(s), model(s), prompt template, metrics, judge config, sample size, seed.
- Output: an MLflow run with logged params, per-example results (as artifacts), aggregate metrics with bootstrapped CIs, and total cost.
- Async batch execution with provider-aware concurrency.
- Each example produces a `Result` dict: example_id, dataset, model, prompt, prediction, gold, metric_results, judge_verdicts, cost, latency, cached.
- The runner is interruptible: Ctrl+C saves partial results to MLflow before exiting.

CLI: `evalforge run --config configs/experiments/baseline.yaml`. Use `click`. Show a `rich` progress bar with running cost.

Files:
- src/evalforge/runner/orchestrator.py
- src/evalforge/runner/tracking.py (MLflow wrapper)
- src/evalforge/cli.py (click entry point, registered in pyproject.toml as `evalforge`)
- configs/default.yaml
- configs/experiments/baseline.yaml (5 models on Spider dev, 100 sampled examples, seed=42)
- tests/unit/runner/test_orchestrator.py (with mocked adapter)

The orchestrator never makes a real API call in unit tests. Use a `MockAdapter` that returns deterministic responses.

Verify:
- Unit tests pass with no real API calls.
- Manual run on 10 examples × 2 models produces an MLflow run viewable with `mlflow ui`.
```

**Acceptance:**
- `evalforge run --config configs/experiments/baseline.yaml --limit 5` works end-to-end.
- MLflow run logs params, metrics, and per-example artifacts.

---

## Phase 8 — Statistical Analysis

**Goal:** Bootstrapped confidence intervals, paired model comparison, Pareto frontier — never report a number without a CI.

**Skills to invoke:** `brainstorming`, `writing-plans`, `test-driven-development`.

**Prompt:**

```
Brainstorm:
- Bootstrap: for each model's metric, sample N=10000 bootstrap replicates and report mean, 2.5th, 97.5th percentiles.
- Paired comparison: when comparing two models on the same examples, use McNemar's test for binary outcomes (correct/incorrect) and paired bootstrap for continuous metrics. Report p-values and effect sizes.
- Pareto frontier: across (cost, latency, accuracy), compute the dominated and non-dominated set. Plot accuracy vs cost with a Pareto-front line.

Implement:
- `src/evalforge/stats/bootstrap.py`: `bootstrap_ci(values, n_resamples=10000, ci=0.95) -> (mean, lo, hi)`.
- `src/evalforge/stats/paired.py`: `mcnemar_test`, `paired_bootstrap_diff`.
- `src/evalforge/stats/pareto.py`: `pareto_frontier(points: list[dict]) -> list[dict]`.
- Tests with hypothesis: bootstrap CIs cover the true mean of synthetic distributions ~95% of the time on repeated synthetic experiments (this is itself a calibration test).
- Tests for Pareto: known input/output pairs.

Plot helpers in `src/evalforge/reporting/plots.py` using matplotlib (SVG output, no PNG screenshots in the README):
- `plot_pareto(results, save_path)`: scatter with frontier line.
- `plot_metric_with_ci(results, metric, save_path)`: bar plot with CI whiskers.
- `plot_judge_agreement_matrix(...)`: heatmap.

Verify: unit tests pass; manual generation of a sample Pareto plot using results from Phase 7 looks correct.
```

**Acceptance:**
- Bootstrap CI is calibrated (verified by hypothesis test).
- McNemar's and paired bootstrap implemented and tested.
- Plot helpers produce publication-quality SVGs.

---

## Phase 9 — Streamlit Dashboard

**Goal:** Multi-page Streamlit dashboard for exploring eval results.

**Skills to invoke:** `brainstorming`, `writing-plans`.

**Prompt:**

```
Brainstorm pages:
1. Overview — table of recent MLflow runs with headline metrics and CIs.
2. Model Comparison — pick two runs, see per-metric deltas, McNemar's p-value, examples where they disagree.
3. Per-Example Drill-Down — filter by difficulty, category, model, correctness; click an example to see question, gold SQL, predicted SQL, executed result diff, judge verdicts.
4. Cost / Latency / Quality — Pareto plot, sortable table.
5. Judge Calibration — kappa values, confusion matrices vs human labels.
6. Regression Tracker — diff against a baseline run, highlight examples that newly failed.

Use Streamlit's multipage app pattern (`pages/` directory). Pull data from MLflow via the tracking client.

Performance: cache MLflow reads with `@st.cache_data(ttl=60)`. The dashboard must feel snappy on a 5k-example run.

Files:
- src/evalforge/reporting/dashboard.py (entry point: `streamlit run`)
- src/evalforge/reporting/pages/01_overview.py
- src/evalforge/reporting/pages/02_compare_models.py
- src/evalforge/reporting/pages/03_drill_down.py
- src/evalforge/reporting/pages/04_pareto.py
- src/evalforge/reporting/pages/05_judge_calibration.py
- src/evalforge/reporting/pages/06_regression.py
- A `Makefile` target: `make dashboard` → `streamlit run src/evalforge/reporting/dashboard.py`

Add a screenshot of each page to `docs/screenshots/` and reference them from the README. The screenshots are part of the deliverable.

Verify: dashboard launches; each page renders without error on the data from Phase 7.
```

**Acceptance:**
- All 6 pages functional.
- Screenshots committed.
- Linked from README.

---

## Phase 10 — CI/CD Regression Detection

**Goal:** GitHub Actions runs a fast eval on every PR, comments the delta on the PR, and fails the build if quality regresses past a threshold.

**Skills to invoke:** `brainstorming`, `writing-plans`.

**Prompt:**

```
Brainstorm the CI strategy:
- On PR open/update: run `evalforge run --config configs/experiments/ci_smoke.yaml --limit 50 --models claude-haiku,gpt-4o-mini`. ~50 examples × 2 cheap models is fast and cheap.
- The "baseline" is the last successful run on main, stored as a JSON artifact in a `baselines` branch (not main — keep main clean).
- After the PR run, compute deltas: per-metric CI of (PR - baseline). If the lower bound of the CI is below -2 percentage points on execution accuracy, fail the build.
- Post a comment on the PR with: a markdown table of metrics with CIs, a list of newly-failing examples, the cost of the run, and a link to the MLflow run uploaded as a workflow artifact.

Demonstration:
- Create a deliberately-bad prompt template at `configs/experiments/regression_demo.yaml` and a separate workflow that runs it on a schedule. Show in the README that this demo run fails the gate, with a screenshot of the PR comment.

Files:
- .github/workflows/eval-regression.yml
- scripts/post_pr_comment.py (uses GITHUB_TOKEN)
- scripts/update_baseline.py (run only on main merges)
- configs/experiments/ci_smoke.yaml
- configs/experiments/regression_demo.yaml
- README.md updated with a "Regression Detection" section featuring the demo screenshot.

Cost guardrail: the workflow caps total spend per run via a config knob; fail closed if exceeded.

Secrets needed in repo: OPENAI_API_KEY, ANTHROPIC_API_KEY (use cheap models only). Document this in CONTRIBUTING.md.

Verify: open a draft PR with a deliberately-bad prompt, observe the CI fail and post a comment.
```

**Acceptance:**
- PR comment renders correctly.
- Regression demo PR is captured as a screenshot.
- Cost guardrail tested.

---

## Phase 11 — Documentation & Write-up

**Goal:** README that opens with results, METHODOLOGY.md that earns trust, blog post draft.

**Skills to invoke:** `brainstorming`, `verification-before-completion`.

**Prompt:**

```
Brainstorm the README structure with the user. The audience is hiring managers and senior engineers who will spend 90 seconds before deciding whether to read further.

The README MUST open with (in this order):
1. One-line description.
2. The headline result table: 5 models × execution accuracy (with 95% CI) on Spider dev set.
3. The Pareto plot SVG.
4. The judge calibration table (kappa values).
5. A 30-second "what makes this different from other LLM eval projects" paragraph.
6. THEN the usual stuff: install, quickstart, architecture, etc.

Also write:
- METHODOLOGY.md: full description of every metric, the judge calibration process, the adversarial set construction, statistical methods, known limitations. This is the document that proves the project is rigorous.
- CONTRIBUTING.md: how to add a new dataset, a new metric, a new judge.
- A 1500-word blog post draft (`docs/blog_post.md`) titled something like "Building an LLM Eval Harness That Doesn't Lie to You" — first-person, candid about what was hard, what was surprising, what's still wrong. This is the artifact you'll actually link from your portfolio.

Polish pass:
- Every public function has a docstring.
- Type hints everywhere.
- A 60-second screencast (or animated GIF) of the dashboard, embedded in the README.
- Project license: MIT (open source).
- A `CITATION.cff` so the project can be cited.

Use `verification-before-completion` to walk through the README as if you were a recruiter who has 90 seconds. If anything is unclear, weak, or unsubstantiated, fix it.

Verify: every link works, every screenshot loads, every code block in the README is copy-pasteable and runs.
```

**Acceptance:**
- README passes the 90-second test.
- METHODOLOGY.md is complete.
- Blog post draft exists.
- License and citation file in place.

---

## Phase 12 (optional but recommended) — Extend to a Second Domain

**Goal:** Prove the abstractions hold by adding a second domain (e.g., RAG faithfulness on a public QA dataset, or code generation on HumanEval).

**Skills to invoke:** `brainstorming`, `writing-plans`.

**Prompt:**

```
Adding a second domain is what turns this from "a text-to-SQL eval project" into "a generic LLM eval harness". Pick one of:

A. RAG faithfulness on a public QA dataset (e.g., HotpotQA or NQ). New components: retrieval evaluator, faithfulness judge.
B. Code generation on HumanEval / MBPP. New components: sandboxed Python executor, test pass-rate metric.
C. Tool-use / function-calling on a synthetic benchmark (you generate). New components: trajectory eval, tool-call accuracy metric.

Brainstorm with the user which one to add. The choice signals the user's interests. (B) is the most expected; (C) is the most differentiating.

Whichever is chosen, the constraints are:
- Reuse the runner, adapter, MLflow tracking, dashboard, CI infrastructure as-is.
- Only the dataset loader, metrics, and possibly judge are new.
- If the abstraction breaks, that's a finding — fix it in the core, document the change.
- Add a new headline result to the README.

This phase signals: "I built an extensible system, not a one-off."
```

**Acceptance:**
- Second domain produces a working `evalforge run` and dashboard view.
- Core abstractions either hold or are improved with documented reasons.
- README includes the second domain's headline result.

---

## Tips for using this file

- **Don't paste the whole file into Claude Code at once.** One phase per session.
- **Always start a phase by re-reading CLAUDE.md.** Sessions don't share memory; CLAUDE.md is how context survives.
- **If a phase fails halfway**, don't push forward — debug it now, with `systematic-debugging`. Bad foundations compound.
- **Commit at the end of every phase** with a descriptive message. The git history is part of the portfolio.
- **Keep the dashboard and README updated as you go**, not at the end. A hiring manager looking at your repo on the day you finish Phase 4 should still see something credible.
