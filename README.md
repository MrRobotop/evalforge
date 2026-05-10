<div align="center">

# evalforge

**A multi-method LLM evaluation harness for text-to-SQL & code generation —
with bootstrapped CIs, calibrated LLM-as-judge, cost/latency Pareto frontiers,
and a CI regression gate that comments on every PR.**

[![CI](https://github.com/MrRobotop/evalforge/actions/workflows/tests.yml/badge.svg)](https://github.com/MrRobotop/evalforge/actions/workflows/tests.yml)
[![Eval regression](https://github.com/MrRobotop/evalforge/actions/workflows/eval-regression.yml/badge.svg)](https://github.com/MrRobotop/evalforge/actions/workflows/eval-regression.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/managed%20by-uv-261230?logo=python&logoColor=white)](https://docs.astral.sh/uv/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![Tests](https://img.shields.io/badge/fast%20tests-538%20passing-brightgreen.svg)](#testing)
[![Datasets: Spider · HumanEval](https://img.shields.io/badge/datasets-Spider%20%C2%B7%20HumanEval-orange.svg)](#datasets)

[Headline numbers](#-headline-numbers) ·
[Quickstart](#-quickstart) ·
[Architecture](#-architecture) ·
[Reproduce the benchmark](#-reproduce-the-headline-numbers) ·
[Extend it](#-extending-evalforge) ·
[Methodology](METHODOLOGY.md)

</div>

---

> **TL;DR.** Most LLM-eval projects you find online are a notebook with one
> accuracy number. `evalforge` is shaped like an internal tool a serious LLMOps
> team would actually use: three stacked methodologies, every metric carries a
> 95% CI, paired-or-fail comparisons, mid-run cost guardrails, deterministic
> caching, and a regression gate that blocks PRs that silently degrade quality.

---

## 📊 Headline numbers

> Real provider runs, **2026-05-10**, deterministic seed `42`. Total spend on
> the entire benchmark: **$0.46**. Re-run cost is **$0.00** (disk cache).

### Spider dev — execution accuracy (100 examples, 3 models)

<!-- begin: docs/assets/headline_table.md (regenerate with scripts/render_readme_assets.py) -->
| Model | Mean | 95% CI | n | Method |
|---|---:|---|---:|---|
| `claude-sonnet-4-6` | **0.450** | [0.350, 0.550] | 100 | percentile_bootstrap |
| `claude-haiku-4-5-20251001` | 0.440 | [0.340, 0.540] | 100 | percentile_bootstrap |
| `groq/llama-3.3-70b-versatile` | 0.360 | [0.270, 0.460] | 100 | percentile_bootstrap |
<!-- end: docs/assets/headline_table.md -->

### HumanEval — pass-rate (50 examples, 3 models)

| Model | Mean | 95% CI | n | Method |
|---|---:|---|---:|---|
| `groq/llama-3.3-70b-versatile` | **1.000** | [1.000, 1.000] | 50 | percentile_bootstrap |
| `claude-haiku-4-5-20251001` | 0.920 | [0.840, 0.980] | 50 | percentile_bootstrap |
| `claude-sonnet-4-6` | 0.920 | [0.840, 0.980] | 50 | percentile_bootstrap |

> The all-passes Llama row is a real result from this 50-example slice, but
> percentile-bootstrap CIs degenerate at p = 1.0 — the published full-set
> Llama-3.3-70B HumanEval score is in the 88–91% band. Honest reporting
> means flagging that, not hiding it.

### Cost vs. accuracy — Pareto frontier

<p align="center">
  <img src="docs/assets/pareto.svg" alt="Cost vs. accuracy Pareto frontier on Spider dev" width="640">
</p>

The frontier line connects non-dominated points. Anything below the line is
strictly worse than at least one model on the line, in both cost and accuracy.

### Run-level breakdown (cost, latency, tokens)

| Domain | Model | Score | Cost (run) | Median latency | In/out tokens |
|---|---|---:|---:|---:|---:|
| Spider | `claude-sonnet-4-6` | 0.450 | $0.1933 | 1442 ms | 46,858 / 3,513 |
| Spider | `claude-haiku-4-5-20251001` | 0.440 | $0.0669 | 826 ms | 46,758 / 4,037 |
| Spider | `groq/llama-3.3-70b-versatile` | 0.360 | $0.0266 | 1222 ms | 41,170 / 2,900 |
| HumanEval | `groq/llama-3.3-70b-versatile` | 1.000 | $0.0097 | 3242 ms | 10,756 / 4,238 |
| HumanEval | `claude-haiku-4-5-20251001` | 0.920 | $0.0682 | 1539 ms | 10,387 / 11,561 |
| HumanEval | `claude-sonnet-4-6` | 0.920 | $0.0976 | 2015 ms | 10,437 / 4,420 |

### LLM-as-judge calibration

<!-- begin: docs/assets/judge_kappa.md -->
_Calibration set + Cohen's κ table is a **deferred go-live step** (Part 4 of
[`docs/RUNBOOK.md`](docs/RUNBOOK.md)). It requires a hand-labelled gold set.
The judge implementation is shipped and unit-tested
([`src/evalforge/judges/`](src/evalforge/judges)) — only the κ-vs-human
numbers are pending._
<!-- end: docs/assets/judge_kappa.md -->

---

## 🚀 Why evalforge

| | |
|---|---|
| **🧪 Three stacked methodologies** | Execution accuracy (binary) → result-set equivalence (semantic) → calibrated LLM-as-judge. No single methodology hides another's blind spots. |
| **📐 Every number has a CI** | Wilson-score for binary proportions when n < 30; percentile bootstrap otherwise. The estimator is **labelled in every report**. |
| **🔁 Paired-or-fail comparisons** | Model-vs-model uses **McNemar** (binary) or **paired bootstrap** (continuous). Unpaired tests on paired data — a classic mistake — the API refuses to make. |
| **🛡️ CI regression gate** | A paired test against a committed baseline JSONL fails the merge if any model regresses past `--threshold` at `--alpha`. Posts a verdict comment on the PR. |
| **💰 Mid-run cost guardrail** | `--max-cost-usd` aborts the orchestrator the moment running spend crosses the limit. A runaway eval that should have cost $1 stops at $1, not $50. |
| **♻️ Deterministic & cached** | `(model, prompt, temperature, seed)` is hashed; same input = cached response. Re-runs are free. Sample selection is `random.Random(seed).sample(...)`. |
| **🧰 Open source through and through** | No SaaS-only deps. `mlflow` (file backend), `duckdb` (in-process SQL), `streamlit`, `litellm`, `scipy`, `statsmodels`. |
| **🔌 Multi-provider, multi-domain** | Claude, OpenAI, Groq, Ollama via `litellm`. Spider + HumanEval today; the metric protocol generalises by design. |

---

## 🏗 Architecture

```
                     ┌───────────────────┐
                     │  config.yaml      │  ← seed, models, sample_size,
                     │  (RunConfig)      │    metrics, judges, cost cap
                     └─────────┬─────────┘
                               │
                ┌──────────────┼──────────────┐
                ▼              ▼              ▼
        ┌────────────┐  ┌────────────┐  ┌────────────┐
        │ load_examples│  │  adapters  │  │  metrics  │
        │ Spider/BIRD/ │  │ litellm +  │  │ exec_acc, │
        │ HumanEval    │  │ disk cache │  │ exact_set,│
        │ /adversarial │  │ + retries  │  │ component,│
        └─────┬────────┘  └─────┬──────┘  │ pass_rate │
              │                 │         └─────┬──────┘
              │                 │               │
              └────► async Orchestrator ◄───────┘
                       (semaphores per provider,
                        running cost ticker,
                        progress callbacks)
                               │
                               ▼
                    ┌──────────────────┐
                    │  Result rows     │   ← pydantic frozen models
                    │  (per-example,   │
                    │   sorted by id)  │
                    └────────┬─────────┘
                             │
            ┌────────────────┼────────────────────────┐
            ▼                ▼                        ▼
     ┌────────────┐   ┌────────────┐         ┌──────────────┐
     │ JSONL +    │   │  stats:    │         │  Streamlit   │
     │ MLflow     │   │  bootstrap │         │  dashboard   │
     │ tracking   │   │  CI, Pareto│         │  (per-page   │
     └─────┬──────┘   │  frontier  │         │   methodology │
           │          │  McNemar,  │         │   guardrails)│
           │          │  paired BS │         └──────────────┘
           │          └─────┬──────┘
           ▼                ▼
    ┌────────────────────────────────┐
    │  CI regression gate            │ ← evalforge regression-gate
    │  baseline.jsonl vs candidate   │   verdict: regressed | unchanged | improved
    │  upserted PR comment           │   exit 1 blocks merge
    └────────────────────────────────┘
```

```mermaid
flowchart LR
    A[YAML config] --> B[Orchestrator]
    D[Spider / HumanEval / Adversarial] --> B
    B -->|prompt + cache key| C[LiteLLM Adapter]
    C -->|cached?| H[(Disk cache)]
    C --> E[Provider APIs<br/>Claude · OpenAI · Groq]
    E --> F[Programmatic Metrics<br/>EA · ESM · Component · pass_rate]
    F --> G[LLM-as-Judge<br/>+ Cohen's κ calibration]
    G --> R[Result rows<br/>JSONL + MLflow]
    R --> S[Bootstrapped CIs · Pareto · Dashboard]
    R --> T[Regression Gate<br/>McNemar / paired bootstrap<br/>PR comment]
```

### Module layout

```
src/evalforge/
├── execution/   # DuckDB SQL sandbox + result-set equivalence comparator
├── adapters/    # ModelAdapter ABC + LiteLLM impl + disk cache + per-provider semaphores
├── data/        # Spider / BIRD / HumanEval / adversarial loaders, schema introspector
├── metrics/     # execution / exact-set / component-match / pass_rate
├── judges/      # LLM-as-judge with versioned prompts + κ-vs-human calibration
├── runner/      # async orchestrator, cost guardrail, MLflow tracking, regression gate
├── stats/       # bootstrap CIs, Wilson, McNemar, paired bootstrap, Pareto frontier
└── reporting/   # Streamlit dashboard, plotting, PR-comment formatter
```

Every cross-module data shape is a Pydantic v2 model (most `frozen=True`).
Most modules ship with **unit + property tests** (Hypothesis) — see
`tests/property/` for the equivalence-relation invariants.

---

## ⚡ Quickstart

```bash
# 1. Clone & install (uv handles the lockfile + venv)
git clone https://github.com/MrRobotop/evalforge.git
cd evalforge
uv sync

# 2. Add your provider keys (the harness silently skips models without one)
cp .env.example .env
$EDITOR .env       # OPENAI_API_KEY / ANTHROPIC_API_KEY / GROQ_API_KEY / HF_TOKEN

# 3. Sanity-check the install
uv run pytest -m fast    # 538 tests, ~10s, no network
```

That's it — you're ready to evaluate.

> **Don't have all the keys?** No problem. The harness drops models it can't
> authenticate and prints which ones it ran. The shipped `baseline.yaml` runs
> two cheap models for ~$0.05.

### Run your first benchmark (~$0.05, ~30s)

```bash
# Pre-fetch Spider once (~250 MB, 169 SQLite databases)
uv run python scripts/download_data.py spider

# Run the baseline experiment
uv run evalforge run \
    --config configs/experiments/baseline.yaml \
    --results-out results/baseline.jsonl \
    --max-cost-usd 1.00
```

### Open the dashboard

```bash
make dashboard          # → http://localhost:8501
```

The dashboard has **four pages**, each enforcing methodology guardrails:

- **Overview** — n, sample size, judge κ band (warns if < 0.4).
- **Cost / Quality** — interactive Pareto frontier with CI ribbons.
- **Compare Models** — paired McNemar / paired bootstrap, with the test choice surfaced.
- **Drill Down** — per-example failures, syntax-highlighted (Python or SQL by `dataset_name`).

---

## 🔁 Reproduce the headline numbers

Anyone with `uv` and the same provider keys should land within **±5%** of the
numbers above. The full procedure lives in [`docs/RUNBOOK.md`](docs/RUNBOOK.md);
the short version:

```bash
# Spider — 3 models × 100 examples, ~$0.30, ~3 minutes
uv run evalforge run \
    --config configs/experiments/spider_dev_5model.yaml \
    --results-out results/spider_dev_5model.jsonl \
    --max-cost-usd 5.00

# HumanEval — 3 models × 50 examples, ~$0.18, ~2 minutes
uv run evalforge run \
    --config configs/experiments/humaneval_5model.yaml \
    --results-out results/humaneval_5model.jsonl \
    --max-cost-usd 2.00

# Regenerate README assets (table + Pareto SVG)
uv run python scripts/render_readme_assets.py \
    --results results/spider_dev_5model.jsonl
uv run python scripts/render_readme_assets.py \
    --results results/humaneval_5model.jsonl --metric pass_rate \
    --out-dir docs/assets/humaneval

# Promote candidates to be the new regression-gate baseline
uv run evalforge update-baseline \
    --from results/spider_dev_5model.jsonl \
    --to baselines/spider_dev.jsonl
```

The cost guardrail (`--max-cost-usd`) is **a hard wall** — if a misconfigured
prompt 10× output tokens, the run aborts mid-flight rather than burning the
full budget.

---

## 🚦 CI regression gate (the part that runs on every PR)

Two GitHub Actions workflows ([`.github/workflows/`](.github/workflows/)):

- **`tests.yml`** — `ruff check` + `ruff format --check` + the fast unit suite.
  Has to be green to merge.
- **`eval-regression.yml`** — runs `evalforge regression-gate` against the
  committed `baselines/ci_smoke.jsonl`, then **upserts** a verdict comment on
  the PR. Exit 1 blocks the merge. Includes a `regression-demo` job that runs
  the gate against a *deliberately-regressed* candidate fixture and asserts
  exit 1 — proof the gate catches what it should.

The PR comment shows: per-model deltas (paired n, baseline mean, candidate
mean, signed Δ in pp, p-value or 95% CI, verdict pill), a movers section
(newly-failed and newly-passed example counts), and a footer disclosing the
threshold + α so reviewers know exactly what "regression" means here.

The verdict is **conservative**: any model regressing fails the run. False
positives are cheaper than missed regressions in CI.

---

## 🧪 Datasets

| Dataset | Purpose | Source | Size | License |
|---|---|---|---:|---|
| [Spider](https://yale-lily.github.io/spider) | Text-to-SQL (cross-DB) | `premai-io/spider` (HF mirror with SQLite DBs) | 1,034 dev examples | CC BY-SA 4.0 |
| [HumanEval](https://github.com/openai/human-eval) | Python code generation | `openai/openai_humaneval` (HF) | 164 problems | MIT |
| Adversarial | Targeted SQL stressors | hand-curated, [`tests/fixtures/tiny_adversarial.jsonl`](tests/fixtures/) | 5 seed (extensible) | MIT |

The Spider zip distributed by Yale is gated on Google Drive; the HF mirror
[`premai-io/spider`](https://huggingface.co/datasets/premai-io/spider) ships
the same `database/<db_id>/<db_id>.sqlite` files the loader expects.

---

## 🧱 Built with (open source, all of it)

| Layer | Choice | Why |
|---|---|---|
| Language | **Python 3.11+** | Ecosystem |
| Package manager | **[uv](https://docs.astral.sh/uv/)** | Fast, reproducible, lockfiled |
| Provider gateway | **[litellm](https://github.com/BerriAI/litellm)** | One interface for OpenAI / Anthropic / Groq / Ollama |
| SQL sandbox | **[duckdb](https://duckdb.org/)** | Zero-config, attaches Spider/BIRD SQLite in-process |
| Experiment tracking | **[mlflow](https://mlflow.org/)** (file backend) | No SaaS lock-in |
| Stats | **[scipy](https://scipy.org/)** + **[statsmodels](https://www.statsmodels.org/)** | Bootstraps, McNemar, Wilson |
| Dashboard | **[streamlit](https://streamlit.io/)** | Fast iteration, sane defaults |
| Lint / format | **[ruff](https://docs.astral.sh/ruff/)** | Single tool, opinionated |
| Tests | **[pytest](https://pytest.org/)** + **[hypothesis](https://hypothesis.works/)** | Property tests for equivalence relations |
| Caching | **[diskcache](https://grantjenks.com/docs/diskcache/)** | Bytes on disk, no Redis |

Every dependency is in [`pyproject.toml`](pyproject.toml); the lockfile
([`uv.lock`](uv.lock)) is committed.

---

## 🧩 Extending evalforge

The eval primitives — **dataset loader · model adapter · metric · judge ·
runner · reporter** — are the product. Adding a new one is small.

<details>
<summary><strong>Add a new model</strong></summary>

1. Drop a row in [`src/evalforge/adapters/pricing.yaml`](src/evalforge/adapters/pricing.yaml):
   ```yaml
   my-new-model: {input: 0.5, output: 1.5}     # USD per 1M tokens
   ```
2. Reference it in any experiment config under `models:`.
3. (Optional) Tune `_DEFAULT_LIMITS` in `src/evalforge/adapters/_concurrency.py`
   if your provider has a tighter rate limit than the defaults.

</details>

<details>
<summary><strong>Add a new dataset</strong></summary>

1. Add a loader in [`src/evalforge/data/loaders.py`](src/evalforge/data/loaders.py)
   that returns `list[EvalExample]`.
2. Wire it into the `dataset` literal in
   [`src/evalforge/runner/config.py`](src/evalforge/runner/config.py) and the
   `load_examples()` switch in `runner/orchestrator.py`.
3. (If non-SQL) populate `task_data` on each `EvalExample` and read it via
   `metric_ctx` in your metric.

</details>

<details>
<summary><strong>Add a new metric</strong></summary>

1. Implement the `Metric` protocol from
   [`src/evalforge/metrics/base.py`](src/evalforge/metrics/base.py): a callable
   `(prediction, gold, ctx) -> MetricResult`.
2. Register it in `_METRIC_REGISTRY` in `runner/orchestrator.py` and add to
   `SUPPORTED_METRICS` in `runner/config.py`.
3. Write a Hypothesis property test in `tests/property/` asserting reflexivity
   + symmetry where they apply.

</details>

<details>
<summary><strong>Add a new judge prompt</strong></summary>

1. Drop a versioned prompt in
   [`src/evalforge/judges/prompts.py`](src/evalforge/judges/prompts.py).
2. Run [`scripts/run_judge_calibration.py`](scripts/run_judge_calibration.py)
   against your hand-labelled set; the report shows κ-vs-human, FP/FN,
   abstention.
3. Ship the judge as **diagnostic** (not metric) until κ ≥ 0.4. The dashboard
   enforces this via `kappa_band` colouring.

</details>

---

## 🗺 Roadmap / how to improve

The headline numbers above are honest but **not done**. The next step-changes:

- [ ] **Judge calibration go-live** — Part 4 of [`docs/RUNBOOK.md`](docs/RUNBOOK.md).
      Build a 50-example hand-labelled SQL calibration set; run all three judge
      prompt variants; commit the κ table. Replaces the placeholder above.
- [ ] **5-model headline run** — re-run with `gpt-4o` + `gpt-4o-mini` once an
      `OPENAI_API_KEY` is wired (the YAML configs already have them as
      commented placeholders).
- [ ] **BIRD-SQL** as a third dataset — the loader is shipped; the dataset
      isn't auto-downloaded yet (Yale Google Drive gate). [`scripts/download_data.py
      bird`](scripts/download_data.py) prints the manual steps.
- [ ] **Local model coverage** — add `qwen2.5-coder:32b` and `deepseek-coder-v3`
      via Ollama for an open-vs-closed Pareto comparison.
- [ ] **Adversarial expansion** — grow [`tests/fixtures/tiny_adversarial.jsonl`](tests/fixtures/)
      from 5 to 50 hand-curated stressors across the documented categories.
- [ ] **Multi-turn / agentic SQL** — current eval is single-shot; the
      [`Orchestrator`](src/evalforge/runner/orchestrator.py) abstracts the
      adapter call, so a tool-use loop slots in cleanly.
- [ ] **Schema-aware retrieval prompts** — RAG-shaped variant of
      `generation.v1` that retrieves `k` similar gold examples per query.

Open issues track each of these — see
[github.com/MrRobotop/evalforge/issues](https://github.com/MrRobotop/evalforge/issues).

---

## 🤝 Contributing

PRs welcome. The contributor checklist is one short page:
[`CONTRIBUTING.md`](CONTRIBUTING.md).

The shape of a good PR:

1. Branch from `main`, work in a worktree if the change spans modules.
2. Failing test first (RED), then implementation (GREEN), then refactor.
3. `ruff check` and `ruff format --check` clean; `pytest -m fast` green.
4. CHANGELOG entry under `[Unreleased]`.
5. If you touched a metric/judge: a calibration or property test must back it.
6. The CI regression gate must pass — it runs on every PR.

Two reviewer-friendly defaults:

- **Verification before completion.** No PR claims "done" without the
  verification step run and pasted in the description.
- **Numbers carry intervals.** A reviewer should never see a bare percentage
  in a PR comment without a CI alongside it.

Read [`METHODOLOGY.md`](METHODOLOGY.md) before proposing a new metric — it
documents the reasoning behind the existing three so you don't accidentally
introduce a fourth that measures the same thing.

---

## 📚 Documentation

- [`METHODOLOGY.md`](METHODOLOGY.md) — what each metric measures, the
  calibration process, statistical methods, **what evalforge does NOT tell you**.
- [`docs/RUNBOOK.md`](docs/RUNBOOK.md) — six-part go-live procedure
  (preflight → smoke → headline → calibration → commit → polish).
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — PR checklist, CI behaviour, how to
  add a new dataset / metric / judge.
- [`CHANGELOG.md`](CHANGELOG.md) — phase-by-phase what landed.
- [`docs/blog_post.md`](docs/blog_post.md) — first-person write-up of the
  design choices.

---

## 📝 Citation

If you use evalforge in your research or production eval pipeline, cite via
[`CITATION.cff`](CITATION.cff) (GitHub renders a "Cite this repository" button
in the sidebar). Bug reports and methodology critique are explicitly welcome.

## License

MIT — see [`LICENSE`](LICENSE).

<div align="center">

—

<sub>Built with conviction, not enthusiasm. If a metric is noisy, this README
says so. If a model is bad at something, the dashboard shows it. The point of
the project is honest measurement, and the README is held to the same bar as
the code.</sub>

</div>
