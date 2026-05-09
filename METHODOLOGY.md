# evalforge — Methodology

This document explains how evalforge measures text-to-SQL model
quality, what each number means, and the limits we openly acknowledge.
A hiring manager or downstream consumer should be able to read this
front-to-back and know exactly what *not* to over-interpret.

## Contents

- [Metrics](#metrics) — Execution Accuracy, Exact Set Match, Component Matching.
- [LLM-as-Judge with calibration](#llm-as-judge-with-calibration) — what the judge measures, prompt variants, the calibration set, ensemble tie-breaks.
- [Adversarial test set](#adversarial-test-set) — categories, draft → review → verify pipeline, what the small-sample numbers don't say.
- [The orchestrator (`evalforge run`)](#the-orchestrator-evalforge-run) — determinism, cost transparency, MLflow logging, prompt versioning.
- [Statistical reporting](#statistical-reporting) — when to use Wilson vs bootstrap, why paired tests, Pareto-frontier sense.
- [The dashboard (`make dashboard`)](#the-dashboard-make-dashboard) — page-by-page, what each page enforces methodologically.
- [The regression gate (CI)](#the-regression-gate-ci) — verdict policy, threshold/alpha defaults, conservative aggregation.
- [Adding a second domain (HumanEval)](#adding-a-second-domain-humaneval) — what changed in the core when text-to-SQL got a code-gen sibling.
- [Known limitations](#known-limitations) — what evalforge does *not* tell you.
- [Reproducibility](#reproducibility) — what's pinned, what tolerance is acceptable.
- [Appendix: how to verify each claim](#appendix-how-to-verify-each-claim) — every methodology claim maps to a test you can run locally.

---

## Metrics

evalforge ships three programmatic metrics. They measure different
things, and they should be reported together.

### Execution Accuracy (EA) — *the headline metric*

For each `(predicted_sql, gold_sql, db_path)` triple, EA scores **1.0**
iff the predicted SQL's result set is *equivalent* to the gold SQL's
result set under the equivalence relation defined in
`src/evalforge/execution/compare.py`. It scores **0.0** otherwise.

Equivalence is:

- multiset-based when the gold SQL has no top-level `ORDER BY`,
  positional otherwise (sqlparse-detected);
- strict on column count, names (whitespace-stripped, case-sensitive),
  and per-cell types;
- lenient on float precision (`math.isclose(rel_tol=1e-6, abs_tol=1e-9)`),
  string case (configurable), and on `NULL` (two `NULL`s match).

`MetricResult.details["error_class"]` categorizes failures so an
aggregator can split a single accuracy number into orthogonal failure
modes:

- `predicted_timeout` — predicted SQL didn't finish within the budget.
- `predicted_error` — predicted SQL raised at parse/execute time.
- `gold_timeout` / `gold_error` — the *benchmark* example is broken;
  these counts are useful for filing dataset bug reports, not for
  comparing models.
- `wrong` — both queries executed cleanly, but their result sets
  diverged. The exact reason (column count, cell value, row count)
  is in `details["equivalence_reason"]`.

EA is binary per example, so when aggregated it follows a binomial
distribution. The right summary is therefore a *proportion with a
confidence interval*, never a bare point estimate. CIs are produced
in the stats layer (`src/evalforge/stats/`, Phase 8).

#### Known EA limitations (and why we accept them)

1. **Strict column-name matching.** `SELECT count(*)` and `SELECT count(1)`
   produce the same scalar but DuckDB names the resulting columns
   differently (`count_star()` vs `count(1)`), so EA scores them as
   inequivalent. Spider's canonical eval ignores column names; our
   strict-names choice surfaces *more* differences and is easier to
   debug, but it produces a slight false-negative bias relative to
   Spider's published numbers. Models can compensate with explicit
   aliases (`SELECT count(*) AS n FROM ...`).

2. **Multi-correct-answer queries.** Some questions admit several
   distinct correct SQL programs that produce different result schemas
   (e.g. ordering of two equally-valid columns). We treat
   schema-divergent answers as wrong unless we can prove equivalence
   cheaply. This produces a small false-negative rate, but the
   alternative — running expensive subset/permutation checks per pair —
   would be slow and would itself have a false-positive risk.

3. **Floating-point near-equality only at scale ~1.** The canonical
   sort key for floats rounds to 9 decimals, which is fine for typical
   Spider values but could mis-align very large floats whose
   tolerance windows exceed 1e-9. Out of scope for current corpora;
   would require an O(n²) tolerance-aware bag matcher to fix.

4. **Database state drift.** EA depends on the exact contents of the
   shipped SQLite file. If the dataset is mutated, scores drift. The
   slow integration test (`tests/slow/test_dataset_health.py`) catches
   broken gold queries; an analogous test catching data drift would
   require committed checksums of the DBs themselves (out of scope).

### Exact Set Match (ESM) — *Spider's original syntactic metric*

ESM scores 1.0 iff the two SQL strings are identical after a fixed
canonicalization:

1. Strip `--` and `/* */` comments.
2. Strip trailing semicolons + whitespace.
3. Lowercase.
4. Collapse runs of whitespace.
5. Strip explicit `AS <alias>` clauses.
6. Sort the top-level SELECT projection list (paren-aware split, so
   commas inside `concat(a, b)` don't break the sorter).

ESM is deliberately a **floor** metric: any predicted SQL that scores 1
on ESM also scores 1 on EA (modulo the column-name caveat above), but
not vice versa. Use the **EA-vs-ESM gap** to reason about *fluency vs.
fidelity*:

- EA == ESM ≈ 0.7: the model produces SQL that's both correct *and*
  conventionally written.
- EA >> ESM (e.g. 0.7 vs 0.4): the model gets the right answer with
  unconventional syntax. Often a *good* sign — the model is reasoning
  semantically rather than pattern-matching.
- EA ≈ ESM ≈ 0.0: not just wrong, but wrong in a way that doesn't even
  look like the right answer.

#### Known ESM limitations

- Implicit table aliases (`FROM users u`) are not normalized; the
  alias gets baked into the canonical form.
- Subquery SELECT projections are not sorted (only the outer one is).
- `UNION` / `INTERSECT` / `EXCEPT` queries: only the *first* SELECT's
  projection list is sorted; subsequent SELECTs in the compound query
  retain their authored order. Practically harmless when predicted and
  gold use the same union shape; surfaces as a false negative when one
  side reorders the projections in the second SELECT.
- Operator-equivalent expressions like `x BETWEEN 1 AND 3` vs.
  `x >= 1 AND x <= 3` score 0. (That's EA's job to catch.)

### Component Matching — *diagnostic, not summary*

Per-clause F1 between the token sets of corresponding clauses (SELECT,
WHERE, GROUP BY, HAVING, ORDER BY). Score is the mean over clauses
that appear in *at least one* side; vacuous matches (a clause absent
in both) are excluded so they don't inflate the number.

**Don't ship a single component-F1 number as the eval headline.** The
useful thing this metric tells you is *which kind of clause* the model
loses fidelity on:

> WHERE-clause F1 of 0.62 (vs 0.91 on SELECT) suggests the model
> handles projections well but struggles with filter conditions.

That's an actionable insight for prompt engineering or fine-tuning;
"component-F1 was 0.78" is not.

#### Known limitations

- WHERE/HAVING clauses are split on top-level `AND` only; queries
  joined by top-level `OR` produce coarser tokens. (Spider/BIRD use
  `OR` rarely, so this is acceptable for now.)
- `JOIN ... ON` predicates are tracked as part of the FROM clause and
  not separately scored.
- Token comparison is lowercase + whitespace-collapsed only — no
  semantic normalization. `WHERE id IN (1, 2)` and `WHERE id IN (2, 1)`
  score 0 even though they're semantically identical.

---

## LLM-as-Judge with calibration

Most LLM-judge implementations skip the calibration step and report a
single agreement number (or worse, no number at all). evalforge's
position is that an uncalibrated judge is an opinion, not a metric —
its number can shift by 0.1+ kappa just from a prompt edit, and a
reader has no way to tell whether a headline accuracy is reflecting
the model or the judge.

### What the judge measures

The judge answers one question per example: *"is this predicted SQL
semantically correct given the question, the gold SQL, and the
schema?"* Outputs a `JudgeVerdict` with three possible `correct`
values:

- `True` / `False`: a confident call.
- `None`: the judge **abstained**. Used when the LLM's response can't
  be parsed, when the response is out of contract, or when an
  ensemble's votes tie. Abstentions are dropped from agreement
  computations and reported separately as the abstention rate.
  Treating abstention as `False` would silently bias kappa downward
  and is the methodological mistake calibration exists to prevent.

### Three prompt variants × two-or-more models

The calibration script evaluates a Cartesian product of prompt
templates (`zero_shot.v1`, `rubric.v1`, `few_shot.v1`) and judge
models. Every `JudgeVerdict` carries the exact `prompt_version` used,
so kappa shifts can be attributed to prompt vs model vs dataset.

Per-config we report:

- **Cohen's kappa** vs human labels — chance-corrected agreement,
  the headline.
- **Percent agreement** — naive baseline, useful for showing how much
  of the headline is "actual signal" vs "lucky alignment".
- **False-positive rate** (judge says correct, human says incorrect)
  and **false-negative rate** (judge says incorrect, human says
  correct). FPR is the dangerous one — a judge that hallucinates
  agreement inflates the headline accuracy. FNR is recoverable in
  error analysis.
- **Abstention rate** — a judge that abstains 50% of the time and
  agrees perfectly on the rest is *not* a good judge.

The recommended config is the one with the highest kappa among
configurations with abstention rate below ~10%. Below kappa 0.6 we
treat the judge as not yet trustworthy and flag the result honestly
rather than ship the number.

### Cold-start calibration via gold-perturbation

The `scripts/build_calibration_set.py` CLI lets a human label 50
examples in roughly 30 minutes without needing a model run on disk.
Half the items present the gold SQL as the "predicted" SQL (likely
labelled correct); the other half present a perturbed version (likely
labelled incorrect, but the user judges). Perturbations include
flipping comparison operators, dropping a SELECT column, replacing
`count(*)` with `count(1)` (a near-equivalent that exercises judge
robustness to subtle differences), and appending an always-false
predicate.

The labelled JSONL goes to `data/calibration/` and is committed — the
labelling time is the value, and once committed everyone can re-run
`run_judge_calibration.py` on the same labels with new judges.

### Ensemble tie-break is a research choice, not a default

`EnsembleJudge(tie_break=...)` exposes three options because the right
choice depends on what's being measured:

- `"abstain"` (default for calibration): two-judge ties produce
  `None`. Keeps kappa honest by surfacing genuine model-disagreement
  cases for human review.
- `"incorrect"` (recommended for headline accuracy): conservative.
  Prefers false negatives over false positives so the reported
  accuracy doesn't get inflated by knife-edge cases.
- `"correct"`: lenient. Use only when missing a true positive is more
  costly than counting a borderline one.

---

## Adversarial test set

A small, hand-reviewed corpus of text-to-SQL questions chosen for
*signal density*: each example targets a specific failure mode that
real models commonly miss. Spider and BIRD's headline accuracy numbers
average over thousands of mostly-easy queries; the adversarial set
inverts that — fewer examples, higher per-example diagnostic value.

### Categories

Each example is tagged with one of seven categories, documented in
`CATEGORIES_DOCUMENTED`:

| Category | What it exercises |
|---|---|
| `schema_perturbation` | The question's natural-language entity doesn't match the schema identifier exactly (`customer` vs `user_id`). Tests entity-resolution. |
| `lexical_trap` | The question contains words that *look* like SQL constructs (`count`, `sum`, `order`) but are used in their natural sense. Tests literal-vs-keyword disambiguation. |
| `ambiguous_quantifier` | Vague comparators like `top`, `best`, `most popular` — multiple ranking columns are plausible. Tests whether the model picks a sensible default and writes the correct ranking SQL. |
| `implicit_join` | The question doesn't name the joining table; the gold SQL must traverse it. Tests schema-graph reasoning. |
| `null_semantics` | Distinguishing "no rows" from "rows where the column is NULL". Tests SQL three-valued-logic correctness. |
| `date_arithmetic` | "Last full quarter", "this year", relative dates. Tests temporal reasoning over a reference date. |
| `negation` | "Never", "no", "without". Tests `NOT IN` / `NOT EXISTS` / `LEFT JOIN+IS NULL` rather than dropping the negation. |

The category list is intentionally small (seven) so each category gets
enough examples (~5 minimum) to produce a useful per-category accuracy
breakdown without exploding the human review burden.

### Pipeline (draft → review → verify → commit)

1. **Draft** (`scripts/draft_adversarial.py`) — uses a strong model
   (default: `claude-sonnet-4-6`) with a category-specific hint to
   produce N candidate (question, gold_sql, rationale) triples for one
   target db_id. Output goes to a *staging* JSONL the human reviews
   next; never directly to the committed dataset.
2. **Review** (`scripts/review_adversarial.py`) — for each candidate:
   - Runs the gold SQL against the actual SQLite via Phase-1
     `execute()`. **Auto-rejects** if the gold doesn't execute (timeout,
     syntax error, unknown table). The auto-reject reason is logged.
   - Otherwise presents question + gold + a result preview and asks
     the human y/n.
3. **Commit** — accepted examples are appended to
   `data/adversarial/spider_adversarial.jsonl` with stable IDs of the
   form `adv_<db_id>_<category>_<seq:04d>`. Rejected candidates and
   reasons go to a sibling `_rejected.jsonl` for audit.

### What's seeded today vs. what's a maintainer task

- **Seeded today:** five hand-curated examples against `tiny.sqlite`
  at `tests/fixtures/tiny_adversarial.jsonl`. They cover five distinct
  categories, all five gold queries execute, and they're loader-
  tested. The seed exists to demonstrate the pipeline; it's not the
  headline corpus.
- **Maintainer task:** the ≥40-example Spider adversarial set, which
  requires Spider data on disk + API keys for drafting. Run the draft
  + review pipeline once per category × db_id pair; the JSONL gets
  committed to `data/adversarial/spider_adversarial.jsonl`.

### What we don't pretend the adversarial set tells us

- It's not representative of Spider's distribution. Aggregating EA
  over Spider dev *and* the adversarial set blends two different
  populations and produces a number that's hard to interpret. Report
  Spider EA, BIRD EA, and adversarial EA *separately*.
- Forty examples is a small sample. Per-category numbers have wide
  confidence intervals and should be reported with them. A model
  scoring 3/5 on `null_semantics` is not meaningfully different from
  one scoring 2/5; both tell you "this model probably can't reliably
  distinguish IS NULL from = NULL".
- It doesn't catch *new* failure modes — only the ones already
  enumerated. Treat it as a regression catcher, not a discovery tool.

---

## The orchestrator (`evalforge run`)

The orchestrator is the layer that ties everything together: load
examples, render the generation prompt, call models, score with
metrics, optionally run judges, persist Results to disk, and (when
configured) log to MLflow. One YAML config = one run; same config +
same seed + same dataset = same numbers.

### Determinism is the north star

- **Examples** are sampled with `random.Random(seed).sample(...)`. The
  same seed always returns the same subset.
- **Per-example tasks** run concurrently and complete out of order, but
  the final `list[Result]` is sorted by `(model_id, example_id)` before
  it's written to disk or logged. Same byte-identical JSONL on every
  run.
- **The disk cache (Phase 3) is the resumability layer.** A re-run with
  the same config rehydrates from the cache; only fresh examples cost
  money. `Result.cached` is preserved end-to-end so the cost dashboard
  can split spend into "this run" vs "lifetime".

### Cost transparency

A `rich` progress bar tickers running cost per-example so a runaway run
gets noticed at $0.50, not $50. The `on_progress(completed, total,
cost_usd)` callback is part of the orchestrator's public API; CLIs and
notebooks both bind to it. Total cost in reports skips `None` values
(missing pricing entries) rather than zeroing them — that's truth-
preserving but biased downward when pricing data is incomplete; the
`cached_fraction` metric is logged alongside so dashboards can show
"this run added $X" vs "this run reused $Y of cached responses".

### What gets logged where

- **`results.jsonl`** (artifact, always written) — one Result row per
  (example, model). The audit trail. Even when MLflow is disabled, this
  file is written to disk because reproducibility doesn't depend on a
  tracking server.
- **MLflow run params** — every config field as a string-typed param.
  Lets the MLflow UI's "compare runs" view diff two runs by config.
- **MLflow run metrics** — per-`(model_id, metric_name)` mean keyed as
  `"<model_id>/<metric_name>"`, plus `total_cost_usd` and
  `cached_fraction`. Bootstrap CIs are NOT logged here; they live in
  the stats layer (Phase 8).
- **MLflow artifacts** — the `results.jsonl` and (when supplied) the
  rendered config YAML. The raw rows are the only thing that can
  reproduce derived numbers.

### Generation prompt is versioned, like everything else

Every Result records the `prompt_version` (e.g. `generation.v1`). When
a prompt edit shifts accuracy by a percentage point, the version string
makes attribution clean — no detective work needed to figure out
whether a kappa or accuracy delta came from the model, the prompt, the
dataset, or the metrics.

---

## Statistical reporting

A point estimate without an interval is a lie of precision. The stats
layer (`src/evalforge/stats/`) produces these for every headline
number reported in the README and dashboards:

### Confidence intervals

- **`bootstrap_ci(values)`** — percentile bootstrap, 10000 resamples
  by default. Use this for *continuous* metrics (component-F1,
  latency, cost) and for binary proportions with n ≥ 30. Calibrated
  on synthetic data: across 200 trials of n=50 draws from N(0,1),
  the 95% CI contains the true mean ~95% of the time (verified by
  unit test).
- **`wilson_ci(successes, n)`** — Wilson score interval for binomial
  proportions. **Strongly preferred** over the bootstrap for binary
  outcomes when n < 30, because the percentile bootstrap
  under-covers in that regime. Calibrated to ~95% coverage at n=30
  with p=0.6 (verified by unit test). The default for all
  per-category adversarial accuracy reports.

The right CI to use is a per-metric decision; the report layer
picks based on (a) is the metric binary?, (b) is n small?

### Paired comparison

When the same example set is scored by two models, *paired* tests
factor out example-difficulty noise and produce far tighter CIs on
the *difference* than independent-proportions tests. Reporting an
unpaired test on paired data is a methodological mistake; the API
enforces equal-length inputs to make the mistake hard.

- **`mcnemar_test(a, b)`** for paired binary outcomes (e.g. EA).
  Exact-binomial p-value derived from the discordant counts. The
  result carries the underlying 2x2 contingency so reports can show
  both the verdict (significant?) and the raw concordant /
  discordant breakdown.
- **`paired_bootstrap_diff(a, b)`** for paired continuous outcomes
  (component-F1, latency). Returns the mean delta + a percentile CI
  on the delta. The CI not bracketing zero is the standard
  significance proxy, but the *effect size* is what the report
  leads with.

### Pareto frontier

`pareto_frontier(points, dimensions=..., lower_is_better=...)`
returns the non-dominated subset of (model, cost, latency,
accuracy) points. The sense of each dimension is **explicit, not
defaulted** — `lower_is_better=[True, True, False]` for
`(cost, latency, accuracy)`. A wrong sense silently inverts the
frontier; making the call site explicit is the cheapest way to
catch that bug at the API boundary.

### What's preserved end-to-end

Per-example raw data (one binary or float per example per metric)
is written to disk as `results.jsonl` regardless of MLflow state.
Aggregate-then-discard is a recipe for non-reproducible numbers;
the JSONL is the audit trail every CI bound is computed from.

---

## The dashboard (`make dashboard`)

A Streamlit multi-page app at `src/evalforge/reporting/dashboard.py`
reads a results JSONL produced by `evalforge run` and offers six
diagnostic views. The data-loading layer
(`src/evalforge/reporting/data.py`) is pure functions, fully unit
tested; the pages are thin renderers that depend only on those
functions, so the *numbers* the dashboard displays are the numbers
the tests verify.

### Pages

1. **Overview** — per-(model, metric) headline summaries with method-
   labelled CIs. Wilson score for binary metrics with n < 30,
   percentile bootstrap otherwise. Small-sample slices flagged with
   a banner so a wide CI isn't mistaken for a confident reading.
2. **Cost / Quality** — Pareto frontier across models on the
   accuracy / cost / latency plane, plus the sortable per-model
   table. Cost rows with missing pricing are excluded from the
   cost mean (not zeroed) to keep the dashboard honest.
3. **Compare Models** — paired comparison with method picked by the
   metric type: McNemar's exact test for binary outcomes,
   paired-bootstrap CI on the mean delta for continuous. **Refuses
   to render** when the two arms scored different example sets,
   raising an explicit error instead of silently dropping examples
   (which would tilt the comparison).
4. **Drill Down** — example browser with model / dataset /
   correctness filters. Click an example to see question, gold SQL,
   predicted SQL, per-metric details, and any judge verdicts side by
   side.
5. **Judge Calibration** — kappa per judge config against committed
   human labels (from Phase 5's calibration JSONL). Abstaining
   verdicts (`correct=None`) are excluded from kappa, matching the
   `evaluate_judge` contract.
6. **Regression Tracker** — diff a candidate run against a baseline
   on `(model_id, example_id, metric)` triples. For binary metrics
   surfaces `newly_failed` (regression) and `newly_passed` (fix)
   example lists; for continuous metrics shows only the per-model
   mean delta.

### Why thin pages on top of a tested data layer

Streamlit pages execute their bodies at import time, which makes
them awkward to unit test. Pulling every aggregation into
`data.py` and unit-testing those functions exhaustively means the
pages can be smoke-tested by importing them under different
fixtures (no Streamlit server needed) — and any regression in the
*numbers* shows up in the data-layer tests, not in a flaky visual
inspection of the dashboard.

### Caching

Each page wraps its loader in `@st.cache_data(ttl=60)` so MLflow
reads and JSONL parses are amortized across re-renders within a
minute. Pages compute view-specific filters fresh each render but
never re-aggregate the underlying numbers.

---

## The regression gate (CI)

Every pull request runs `evalforge regression-gate` against a
committed `baselines/<config>.jsonl`. The gate's contract:

- For each model present in **both** runs, run a paired test
  (McNemar exact-binomial for binary metrics, paired bootstrap for
  continuous). Models in only one run are dropped silently from
  the per-model table; the run-level verdict still considers them.
- Classify each model: **regressed** if delta ≤ `--threshold` *and*
  the test rejects "no change" at `--alpha`; **improved** if delta
  > 0 *and* significant; otherwise **unchanged**. Defaults are
  `threshold = -0.02` (2 pp drop) and `alpha = 0.05`.
- Aggregate to a run-level verdict **conservatively**: any model
  regressing → run regresses. Better one false alarm than one
  silent regression in CI.
- Misconfigured runs (zero paired models — e.g. baseline and
  candidate evaluated different model lists) → verdict
  `unchanged` but **exit code 1**. The PR comment surfaces the
  cause; the CI step turns red so the bad config isn't ignored.

The gate's PR comment is rendered by a *pure* markdown formatter;
the GitHub CLI glue lives in a separate module so the formatter is
fully unit-testable without auth. A marker comment
(`<!-- evalforge-pr-comment -->`) makes the upsert idempotent: CI
runs every push and the same comment updates in place rather than
appending a new one each time.

The companion `regression-demo` job runs the gate against a
deliberately-regressed fixture and asserts exit code 1, so CI
history shows the gate working — not just passing. The
demo fixture is sized (n = 20) so a 15/0 McNemar split clears
α = 0.05; a smaller fixture would hit the gate's small-n honesty
wall and the demo would silently mislead.

---

## Adding a second domain (HumanEval)

Phase 12 added HumanEval (Python code generation, 164 problems
from OpenAI) as the harness's second flagship domain. The point
of doing this — beyond shipping a second number — was to *test*
whether the harness's abstractions held up outside text-to-SQL.

**Two abstraction cracks surfaced.** Both got fixed in the core
rather than papered over with adapters or aliases.

### Crack 1: the metric protocol was SQL-shaped

`Metric.__call__` used to take `(predicted_sql, gold_sql, db_path)`.
Three out of three production metrics were SQL metrics, so this
felt like the natural shape. But for HumanEval there is no
`db_path`; instead the metric needs `test_code` and `entry_point`
to know what assertions to run and which function symbol to find
in the candidate's namespace.

The fix was to generalise the third argument to a generic
`ctx: Mapping[str, Any]`. SQL metrics now read `ctx["db_path"]`;
the new `pass_rate` metric reads `ctx["test_code"]` and
`ctx["entry_point"]`. The orchestrator builds `ctx` from the
example's `task_data` dict (an `_UniformExample` field that
carries domain-specific extras the protocol shouldn't know
about). New metrics can pick whatever keys they need from
`ctx` without changing the type signature.

### Crack 2: `Result.predicted_sql` and `Result.gold_sql` were lying

These two fields stored the model's output and the reference
answer for every example. For SQL they're well-named. For
HumanEval, putting Python code into a field literally called
`predicted_sql` would be a daily reminder that the field name
is wrong. We renamed them to `prediction` and `gold` and
migrated the committed CI baseline JSONLs (40 rows each).

The Drill Down dashboard page picks `python` or `sql`
syntax-highlighting based on `dataset_name`, so a HumanEval row
in the dashboard renders Python correctly without per-domain
plumbing.

### What stayed unchanged

- The orchestrator's async batching, MLflow tracking, disk cache,
  cost guardrail, regression gate, and PR-comment formatter all
  work on HumanEval without modification — the run loop is
  domain-agnostic, and `dashboard_pages` test that the dashboard
  smoke-imports cleanly with code-gen data via the same fixtures.
- SQL-domain APIs (judges, schema introspector, equivalence
  comparator, adversarial loader) kept their `predicted_sql` /
  `gold_sql` parameter names. They're SQL-specific by design;
  forcing them into the generic naming would have made the SQL
  call sites less readable for no gain.
- The headline statistical machinery (Wilson + bootstrap CIs,
  McNemar + paired bootstrap, Pareto frontier) generalises
  unchanged because it consumes `metric_scores` dicts, not
  domain-specific fields. The only Phase-12 registration step
  was adding `pass_rate` to `is_binary_metric()` so the gate
  picks McNemar (not paired bootstrap) when comparing two
  HumanEval runs.

### What's specific to HumanEval

- **Subprocess sandbox.** Every candidate runs in a fresh
  `sys.executable` child with a wall-clock timeout (default
  10s) and best-effort `RLIMIT_AS` / `RLIMIT_CPU` limits. LLM
  code is never `exec`'d in the harness process. See
  `src/evalforge/execution/python_sandbox.py`.
- **No judges, today.** The judge layer's prompts are
  SQL-equivalence prompts. A code-gen judge ("does this Python
  function correctly implement the docstring?") is a sensible
  future addition; the protocol already supports it (it's
  abstain-or-classify, not SQL-bound), but Phase 12 didn't ship
  one because `pass_rate` is a strict ground-truth metric and
  doesn't need a judge sanity-check.
- **The headline number is `pass_rate` (binary).** Same
  Wilson-vs-bootstrap CI rule as Spider's execution accuracy.
  HumanEval's standard reporting includes `pass@k` for k > 1;
  evalforge ships `pass@1` only (one sample per example) — see
  Known limitations.

---

## Known limitations

evalforge is built to be honest about its own scope. The following
are *known* limitations, not bugs to fix:

- **No out-of-distribution claim.** Spider and BIRD numbers do not
  predict performance on a novel schema or domain. The adversarial
  set probes specific failure modes (negation, schema perturbation,
  null semantics, etc.) but it is not a general OOD benchmark.
- **No safety / robustness.** evalforge does not detect prompt
  injection, jailbreaks, data-exfiltration patterns, or hallucinated
  schema references. A model that scores high here may still be
  unsafe; that's outside this project's scope.
- **Latency is per-call only.** `ModelResponse.latency_ms` and
  `MetricResult.details` capture wall-clock for the single call;
  evalforge does not benchmark throughput, concurrency limits, or
  tail latency under load.
- **Cost is provider-list-price.** `pricing.yaml` records list
  prices as of the date in the file. Negotiated rates, volume
  discounts, and Anthropic / OpenAI batch APIs are not modelled.
  Models without a `pricing.yaml` entry have `cost_usd = None` and
  are excluded from cost roll-ups (never zeroed — that would lie).
- **Judge calibration is per-config.** A judge calibrated on
  Spider-style queries does not transfer to BIRD or to a new
  domain. The kappa-vs-human numbers ship with the calibration set
  they were measured on, and the dashboard's Judge Calibration
  page warns when a judge is being used outside that set.
- **Adversarial set is small.** The seed corpus is hand-curated and
  intentionally small (5 examples in `tests/fixtures/`). Pass-rate
  numbers on the adversarial set carry **wide CIs**; treat them as
  *qualitative* signals, not headline numbers.
- **Two domains, today.** The flagship benchmark is text-to-SQL;
  HumanEval (Python code generation) was added in Phase 12 to
  validate the abstractions. The shape required two breaking
  changes in the core (metric protocol's third arg → `ctx` dict,
  `Result.predicted_sql/gold_sql` → `prediction/gold`) — both
  documented under "Adding a second domain (HumanEval)" above.
  A third domain would now be a strictly additive change.
- **HumanEval ships pass@1, not pass@k.** A single sample per
  example, scored binary. Standard HumanEval reporting at k=10
  or k=100 needs n samples per example with a higher-temperature
  decode; we don't do this today. The tradeoff: pass@1 is
  cheaper and more reproducible; pass@k surfaces the *capacity*
  of a model rather than its single-shot reliability.
- **No certification.** Nothing in evalforge's output certifies a
  model as production-ready. We surface evidence; the buyer reads it.

---

## Reproducibility

Every metric run is deterministic given:

- A pinned model version (`model_id` in pricing.yaml + provider).
- A pinned dataset version (DVC-tracked).
- A pinned codebase commit.

Reproductions within ~5% of headline numbers are expected. Reproductions
*outside* that band are bugs we want to hear about.

---

## Appendix: how to verify each claim

This methodology document makes several load-bearing claims. Each
one is backed by a unit, property, or integration test that you
can run locally. When you want to know "is this still true?", run
the test:

| Claim | Where it's tested |
|---|---|
| Result-set equivalence is reflexive, symmetric, multiset-invariant | `tests/property/test_compare_properties.py` (Hypothesis) |
| Execution Accuracy correctly classifies error vs wrong vs correct | `tests/unit/metrics/test_execution.py` |
| Exact Set Match is alias-, comment-, whitespace-invariant | `tests/unit/metrics/test_exact_match.py` |
| Component Match excludes vacuous matches | `tests/unit/metrics/test_component.py` |
| Metric reflexivity & symmetry hold for all three metrics | `tests/property/test_metrics_properties.py` |
| Cohen's kappa correctly handles abstained verdicts | `tests/unit/metrics/test_agreement.py` |
| LLM judge JSON-extracts even from messy responses | `tests/unit/judges/test_llm_judge.py` |
| Ensemble tie-break is configurable; not hardcoded | `tests/unit/judges/test_ensemble.py` |
| Bootstrap CI is calibrated to ~95% coverage on N(0,1) at n=50 | `tests/unit/stats/test_bootstrap.py::test_bootstrap_ci_calibration_on_normal` |
| Wilson CI is calibrated on binomial draws at n=30 | `tests/unit/stats/test_bootstrap.py::test_wilson_ci_calibration_on_binomial` |
| McNemar exact-binomial returns p=1 on full agreement | `tests/unit/stats/test_paired.py` |
| Paired bootstrap CI excludes zero only when one side dominates | same file |
| Pareto frontier sense (lower/higher-is-better) is explicit | `tests/unit/stats/test_pareto.py` |
| Disk cache is hit-on-repeat for the same `(model, prompt, temp, seed)` | `tests/unit/runner/test_cache.py` |
| Orchestrator is deterministic given (config, dataset, cache) | `tests/unit/runner/test_orchestrator.py::test_sample_size_subsamples_deterministically` |
| Cost guardrail aborts mid-run, exits 1, doesn't persist partial | `tests/unit/runner/test_cost_guardrail.py` and `test_cli.py::test_run_max_cost_usd_aborts_on_budget_exceeded` |
| Regression gate aggregates conservatively (any model regresses → run regresses) | `tests/unit/runner/test_regression_gate.py::test_compute_gate_aggregates_conservatively_one_bad_model_fails_run` |
| Misconfigured gate (no paired models) exits 1 | same file, `test_compute_gate_skips_models_only_in_one_run` |
| PR comment renderer suppresses the movers section when empty | `tests/unit/reporting/test_pr_comment.py` |
| GitHub upsert is idempotent (PATCH if marker found, else POST) | `tests/unit/reporting/test_github.py::test_upsert_updates_existing_comment_in_place` |
| Streamlit pages smoke-import cleanly under fixture data | `tests/unit/reporting/test_dashboard_pages.py` |
| Adversarial loader errors loudly on duplicate IDs | `tests/unit/data/test_adversarial_loader.py` |
| Python sandbox subprocess-isolates between sequential runs | `tests/unit/execution/test_python_sandbox.py::test_subprocess_isolation_between_runs` |
| Python sandbox wall-clock timeout fires on infinite loop | `tests/unit/execution/test_python_sandbox.py::test_infinite_loop_in_candidate_times_out` |
| Python sandbox missing entry_point fails loudly (not silent pass) | `tests/unit/execution/test_python_sandbox.py::test_missing_entry_point_is_a_fail_with_clear_error` |
| HumanEval loader rejects duplicate task_ids | `tests/unit/data/test_humaneval_loader.py::test_load_humaneval_rejects_duplicate_task_ids` |
| pass_rate metric raises loudly when ctx is missing test_code/entry_point | `tests/unit/metrics/test_pass_rate.py::test_missing_ctx_keys_raise_loudly` |
| Orchestrator HumanEval branch end-to-end via MockAdapter | `tests/unit/runner/test_orchestrator.py::test_humaneval_branch_runs_end_to_end` |
| extract_python strips ```python fences in HumanEval responses | `tests/unit/runner/test_orchestrator.py::test_humaneval_strips_python_code_fence_in_extraction` |

Run the full set:

```bash
uv run pytest -m fast -q          # all of the above except the slow/integration tiers
uv run pytest -m integration      # real model calls, requires .env
uv run pytest -m slow             # dataset health (needs Spider/BIRD on disk)
```

If a claim above is no longer true, the corresponding test will
fail. If you find a methodology claim in this document that *isn't*
in this table, that's a documentation bug — please open an issue
or PR.
