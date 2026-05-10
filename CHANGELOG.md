# Changelog

All notable changes to this project will be documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Phase 13 — Go-live headline numbers: first real provider runs (Anthropic + Groq) populating the README's Spider dev and HumanEval tables with real means and bootstrapped 95% CIs. New committed configs `configs/experiments/spider_dev_5model.yaml` and `configs/experiments/humaneval_5model.yaml`; new committed regression-gate baselines `baselines/spider_dev.jsonl` (3 models × 100 Spider examples) and `baselines/humaneval.jsonl` (3 models × 50 HumanEval examples). Total provider spend on the go-live: ~$0.46.
- `docs/RUNBOOK.md` — six-part go-live procedure covering preflight, smoke test, headline runs, judge calibration, and CI watch.

### Fixed
- `scripts/download_data.py spider` now fetches `premai-io/spider` (which ships the `database/<db_id>/<db_id>.sqlite` files the loader expects) instead of `xlangai/spider` (parquet-only). The script also copies `validation.json` to `dev.json` after download so the loader's expected path resolves.
- Lowered the default Groq concurrency from 8 to 1 in `src/evalforge/adapters/_concurrency.py`. The free tier's 12k tokens-per-minute ceiling can't sustain higher under Spider-sized prompts; the override mechanism still lets paid Dev-tier users bump it back up.

### Added
- SQL execution sandbox (`src/evalforge/execution/sandbox.py`) running Spider/BIRD-style queries against attached SQLite via DuckDB, with per-query timeouts enforced by a watchdog calling `connection.interrupt()`.
- Result-equivalence comparator (`src/evalforge/execution/compare.py`) with documented equivalence relation: error-aware short-circuits, strict column-name positional matching, multiset row comparison by canonical sort key, top-level `ORDER BY` detection via sqlparse, NULL/bool/numeric-tolerance/string-case cell rules.
- Hypothesis properties (`tests/property/test_compare_properties.py`) covering reflexivity, symmetry, and multiset-invariance.
- Phase 2 — Dataset loading: `EvalExample` Pydantic model, `SchemaIntrospector` with byte-stable `CREATE TABLE` rendering via the sqlite3 stdlib, `load_spider_dev()` / `load_bird_dev()` resolving `$EVALFORGE_DATA_ROOT`, and a `scripts/download_data.py` Click CLI that fetches Spider via HuggingFace and prints manual BIRD instructions.
- Slow cross-phase integration test (`tests/slow/test_dataset_health.py`) that runs 50 sampled gold queries from each dataset through Phase-1 `execute()`.
- Phase 3 — Model adapter layer: `ModelAdapter` ABC + `ModelResponse` Pydantic model, `LiteLLMAdapter` (cache lookup → per-provider semaphore → tenacity-retried `litellm.acompletion` → cost compute → cache write), `_pricing` helper with warn-once on missing entries, `_concurrency` provider+semaphore registry, and `ResponseCache` wrapping diskcache.
- `pricing.yaml` seeded with current Claude/OpenAI/Groq/Ollama models; dated 2026-05-08.
- Real-API integration test in `tests/integration/test_litellm_real.py` (skipped without API keys).
- Phase 4 — Programmatic metrics: `MetricResult` Pydantic model + `Metric` protocol, `ExecutionAccuracyMetric` (binary; categorized failure classes via `details.error_class`), `ExactSetMatchMetric` (paren-aware projection sort + comment/alias/whitespace canonicalization), `ComponentMatchMetric` (per-clause F1 over SELECT/WHERE/GROUP BY/HAVING/ORDER BY; vacuous-match exclusion).
- Hypothesis property tests for metric reflexivity and symmetry.
- `METHODOLOGY.md` documenting what each metric measures, known limitations, and the project's approach to statistical reporting.
- Phase 5 — LLM-as-Judge with calibration: `Judge` ABC + `JudgeVerdict` (with abstain semantics), three versioned prompt templates (zero-shot, rubric, few-shot), `LLMJudge` with defensive JSON extraction, `EnsembleJudge` with configurable tie-break, `cohens_kappa` + `JudgeAgreement` with abstention accounting and FP/FN rates.
- `scripts/build_calibration_set.py` (interactive cold-start labeling via gold perturbations) and `scripts/run_judge_calibration.py` (multi-config judge run with markdown report).
- METHODOLOGY.md updated with the LLM-as-Judge + calibration methodology.
- Phase 6 — Adversarial test infrastructure: `AdversarialExample` Pydantic + `load_adversarial_set` (warns on undocumented categories, errors on duplicate IDs); `scripts/draft_adversarial.py` (LLM-drafted candidates per category × db_id) and `scripts/review_adversarial.py` (interactive accept/reject with auto-reject on gold-SQL execution failure).
- Hand-curated 5-example seed at `tests/fixtures/tiny_adversarial.jsonl` covering schema_perturbation, implicit_join, negation, null_semantics, ambiguous_quantifier — all gold queries verified to execute against `tiny.sqlite` by an integration test.
- METHODOLOGY.md updated with the adversarial-set methodology, category catalog, and explicit caveats on what the small-sample numbers do and don't tell you.
- Phase 7 — Orchestrator: `RunConfig` Pydantic + YAML loader (cross-field validation), `Result` Pydantic + aggregation helpers, `Orchestrator` async run loop with deterministic sampling and progress callbacks, `MockAdapter` (shipped in `src/`) for dry-runs without API keys, MLflow tracking (params + metrics + JSONL artifact + run-id stamping), versioned `generation.v1` prompt + `extract_sql` post-processor.
- `evalforge` console-script entry point (registered in `pyproject.toml`) with `evalforge run --config path.yaml [--limit N]` and a rich progress bar that surfaces running cost.
- `configs/experiments/baseline.yaml` — Spider dev / 100 sampled examples / two cheap models / EA+ESM+Component metrics; reproducible via `evalforge run --config configs/experiments/baseline.yaml`.
- METHODOLOGY.md updated with the orchestrator's determinism, cost-transparency, and per-run-vs-lifetime accounting principles.
- Phase 8 — Statistical analysis: `bootstrap_ci` (percentile, calibrated to ~95% coverage on synthetic data) + `wilson_ci` (preferred for binary proportions when n<30), `mcnemar_test` (exact-binomial paired binary) + `paired_bootstrap_diff` (paired continuous), `pareto_frontier` with explicit per-dimension sense to prevent silent inversion bugs.
- SVG plot helpers in `src/evalforge/reporting/plots.py`: `plot_pareto`, `plot_metric_with_ci`, `plot_judge_agreement_matrix`. Headless `Agg` backend; SVG-only output for clean version control and resolution-independent README embedding.
- METHODOLOGY.md "Statistical reporting" section rewritten with concrete CI/test guidance, including when to prefer Wilson over bootstrap and why Pareto sense must be explicit.
- Phase 9 — Streamlit dashboard: pure-function data layer (`load_results_jsonl`, `summarize_run`, `cost_quality_points`, `compare_models` with paired-or-fail, `regression_diff`, `judge_agreement_matrix`, `filter_results`) with full unit-test coverage, plus six Streamlit pages (Overview, Cost/Quality, Compare Models, Drill Down, Judge Calibration, Regression Tracker) that smoke-test cleanly via env-var-injected fixtures.
- `make dashboard` target launches the dashboard via `streamlit run src/evalforge/reporting/dashboard.py`.
- METHODOLOGY.md gains a "dashboard" section explaining the thin-pages-on-tested-data-layer split and why each page enforces methodological honesty (method-labelled CIs, paired-or-fail comparisons, small-n warnings, missing-pricing exclusion).
- Phase 9 polish — UI/UX pass on every dashboard page. Shared `_ui.py` formatting + glossary helpers (consistent number formatting; `kappa_band` / `delta_color` / `fmt_p_value` / etc.) so the dashboard's vocabulary stays consistent across pages. Each page now leads with **headline cards** (best EA, cheapest model, top regression count, best judge), followed by sortable tables marked with frontier / winner / band emojis (🥇 🏁 🔴 🟢), color-coded delta legends, and per-page glossary expanders that explain the technical terms (kappa, McNemar, paired bootstrap, percentile bootstrap, Wilson, Pareto frontier).
- Drill Down: searchable example picker, active-filter chips, side-by-side gold/predicted SQL with a unified-diff expander, and a lazily-loaded schema panel showing the example's `CREATE TABLE` statements.
- Compare Models: verdict banner ("✅ A wins", "✅ B wins", "⚖️ inconclusive") with the test name + p-value or CI; 2x2 contingency grid for binary metrics.
- Regression Tracker: total-mover headline (newly failed vs newly passed across all model/metric slices), per-model expanders sorted by regression count, color-coded delta legend.
- Judge Calibration: best-judge card with kappa-band classification, sorted-by-kappa-desc table, ranked heatmap.
- Pareto SVG is `@st.cache_data`-keyed on the points payload so it doesn't regenerate every render.
- Phase 10 — CI regression detection: `--max-cost-usd` cost guardrail on `evalforge run` (composes with the rich progress bar; raises `CostBudgetExceeded` mid-run when cumulative spend crosses the limit, exits 1 without persisting partial results so re-runs aren't double-billed).
- `evalforge regression-gate` (paired McNemar for binary metrics, paired bootstrap for continuous; conservative aggregation: any model regressing fails the run; misconfigured runs without paired models fail loudly with exit 1), plus pure markdown PR-comment renderer (`render_pr_comment` — verdict header, per-model table with method-labelled significance, movers section suppressed when empty, threshold/alpha disclosure footer) and `gh`-CLI upsert glue (`upsert_pr_comment` — list+PATCH if marker found, else POST; injectable runner so unit tests script responses without subprocess).
- `evalforge update-baseline` (validate-then-copy; refuses empty source files), `evalforge post-pr-comment` (idempotent comment upsert with `--dry-run` and `EVALFORGE_PR_COMMENT_DRY_RUN=1` for CI debugging without auth), `mock` and `mock:<sql>` adapter aliases recognised by `_default_adapter_factory` so configs can run without API keys.
- `.github/workflows/tests.yml` (lint + fast suite on every push/PR) and `.github/workflows/eval-regression.yml` (smoke gate posts PR comment + regression-demo job asserts the gate exits 1 on a deliberately-broken candidate).
- `baselines/ci_smoke.jsonl` and `tests/fixtures/ci_regression_demo.jsonl` (synthesised by `scripts/build_ci_fixtures.py`; n=20 sized so a 15/0 McNemar split clears alpha=0.05).
- `CONTRIBUTING.md` covering the PR checklist, the gate's defaults, and how to promote a known-good candidate to the new baseline.
- README "CI: regression detection on every PR" section explaining the gate's verdict policy and the headline guardrail flag.
- Phase 11 — Documentation & write-up: results-first README rewrite (5-model EA table with method-labelled CIs, cost/accuracy Pareto SVG, judge calibration kappa table, "what makes this different" bullets, expanded Quickstart, architecture tree, doc grid). Numbers are placeholder until the first 5-model Spider run; structure and rendering pipeline are production-ready.
- `scripts/render_readme_assets.py` (Click CLI) generates the README's three headline assets — `docs/assets/{headline_table.md, pareto.svg, judge_kappa.md}` — from a results JSONL. Hand-rolled placeholder mode (no `--results`) so a fresh clone never shows a broken `<img>`. Subprocess-driven smoke tests cover both modes.
- `LICENSE` (MIT, copyright 2026 Rishabh Patil) and `CITATION.cff` (CFF 1.2.0 metadata for portfolio-citable references).
- `METHODOLOGY.md` extensions: top-of-file Contents block, new "The regression gate (CI)" section (per-model verdict rule, conservative aggregation, the n=20 demo-fixture sizing rationale, idempotent marker-based PR comments), expanded "Known limitations" (replaces the brief "What we don't claim"; covers OOD, safety/robustness scope, per-call latency only, list-price cost, per-config judge calibration, single-domain caveat, no-certification framing), and a "How to verify each claim" appendix tabling 22 specific methodology claims to specific test files (every test in the table green at the time of writing).
- `CONTRIBUTING.md` extension: three walkthroughs for the most common contribution shapes (new dataset, new metric, new judge) — exact files, contracts, registration hooks, required tests.
- `docs/blog_post.md`: 1497-word first-person draft titled "Building an LLM Eval Harness That Doesn't Lie to You", anchored in shipped code (Phase 5 calibration, Phase 8 stats, Phase 10 gate + cost guardrail) and candid about what's still wrong (placeholder headline numbers, tiny adversarial set, single domain, no screencast yet).
- Public-API docstring + type-hint audit: 33 missing docstrings filled across `src/evalforge/` (one-line, imperative-mood); ruff config now enforces `D101/D102/D103/D401` with a tests/scripts ignore group; AST sweep confirmed zero missing return or argument annotations.
- Phase 12 — Second domain (HumanEval code generation): the harness now scores Python code against OpenAI's HumanEval benchmark. Adding the second domain stress-tested the abstractions, surfacing two cracks — both fixed in the core: the `Metric` protocol's third arg is now a generic `ctx: Mapping[str, Any]` (SQL metrics read `ctx["db_path"]`, `pass_rate` reads `ctx["test_code"]` and `ctx["entry_point"]`), and `Result.predicted_sql/gold_sql` were renamed to `prediction/gold` (committed CI baseline JSONLs and `scripts/build_ci_fixtures.py` migrated together).
- `src/evalforge/execution/python_sandbox.py`: subprocess-isolated Python sandbox. Each candidate runs in a fresh `sys.executable` child with a wall-clock timeout (the primary safety wall) and best-effort `RLIMIT_AS`/`RLIMIT_CPU`. JSON-encodes the candidate / test / entry_point into the runner template so quoting characters in LLM output (triple quotes, backticks) cannot break out of the string literal. Verdict is strictly `returncode == 0 → passed`; no partial-credit heuristics. 9 TDD tests cover pass, wrong-answer, syntax error, infinite-loop timeout, missing entry_point (loud failure, not silent pass), runtime exception, stdout pollution, subprocess isolation between sequential runs, and bool-typed result fields.
- `src/evalforge/data/humaneval.py` + `tests/fixtures/tiny_humaneval.jsonl`: HumanEval loader fetches `openai/openai_humaneval` via `huggingface_hub` (no `datasets` lib dependency) and falls back to `$EVALFORGE_HUMANEVAL_PATH` JSONL for offline reproduction. Errors loudly on duplicate task_ids.
- `src/evalforge/metrics/pass_rate.py`: thin shim around the sandbox; binary metric (registered with `is_binary_metric()` so the regression gate picks McNemar over paired-bootstrap and CIs use Wilson at small n). Failure-class taxonomy mirrors `ExecutionAccuracy` so the dashboard's failure-class breakdown groups consistently across SQL and code-gen runs.
- `src/evalforge/runner/orchestrator.py`: per-example task branches on `example.db_path is None`. Non-SQL branch skips schema introspection, uses `extract_python` instead of `extract_sql`, populates `ctx` from `example.task_data`, and skips judges (current judges are SQL-prompt-specific).
- `src/evalforge/runner/prompts.py`: new `humaneval.v1` generation prompt and `extract_python` helper that strips ```python or bare ``` fences. The dataset Literal in `RunConfig` and `SUPPORTED_METRICS` whitelist updated to recognise `humaneval` and `pass_rate`.
- `configs/experiments/humaneval.yaml`: 50-example baseline against two cheap models (Claude Haiku 4.5 + GPT-4o-mini), `pass_rate` only, no judges. README adds a "Second domain — HumanEval pass-rate" subsection with the same placeholder pattern as the SQL table.
- METHODOLOGY.md adds an "Adding a second domain (HumanEval)" section documenting the two abstraction cracks (metric protocol ctx, Result field rename) and what stayed unchanged (orchestrator, MLflow, cache, regression gate, dashboard, statistical machinery). Verify-each-claim appendix gains 7 new test references covering the sandbox, loader, and orchestrator branch.
- Dashboard: Drill Down page picks Python or SQL syntax-highlighting based on `dataset_name`; `_ui.py` glossary gains a `pass_rate` entry. All 95 reporting tests still pass without per-page changes — the abstraction generalisation paid off.

### Notes
- `litellm_adapter.py` resolves `ResponseCache` lazily (module-level helper) to break a real circular import that surfaces only when downstream code imports `evalforge.runner.prompts` before importing `evalforge.adapters`.

### Dependencies
- Added `sqlparse>=0.5`.
- Added `huggingface_hub>=0.20`.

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
