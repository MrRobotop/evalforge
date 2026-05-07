# CLAUDE.md

This file is the persistent context for Claude Code working on this repository. Read it at the start of every session.

---

## Project: `evalforge` — A Multi-Method LLM Evaluation Harness for Text-to-SQL

**One-line description:** A production-grade evaluation harness that scores LLMs on text-to-SQL with three stacked methodologies (deterministic execution accuracy, semantic result equivalence, calibrated LLM-as-judge), tracks regressions across model versions and prompt changes, and reports cost/latency/quality Pareto curves.

**Why this exists:** Most LLM eval projects you see are LangChain demos with a single accuracy number. This project is built like an internal tool a serious LLMOps team would actually use: reproducible, extensible to other domains, statistically honest, and CI-integrated.

**Audience:** Hiring managers and senior engineers reviewing a portfolio. The README, methodology doc, and dashboard are first-class deliverables — not afterthoughts.

---

## Goals (ordered)

1. **Correctness over surface area.** A small evaluation done rigorously beats a sprawling one done loosely. Every metric must have a defined contract and a unit test.
2. **Reproducibility.** Anyone with `uv` and an API key can clone the repo and reproduce the headline numbers within ~5%.
3. **Extensibility to other domains.** The eval primitives (dataset loader, model adapter, metric, judge, runner, reporter) are the product. Text-to-SQL is the flagship demonstration.
4. **Statistical honesty.** Every reported number has a confidence interval. Judge-vs-human agreement is reported, not hidden.
5. **Production hygiene.** Async batch eval, result caching, deterministic seeds, cost/latency tracking, CI regression detection.

---

## Tech Stack (all open source unless explicitly noted)

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Ecosystem |
| Package manager | `uv` | Fast, reproducible, lockfiles |
| LLM gateway | `litellm` | One interface for OpenAI / Anthropic / open models |
| Local model serving | `ollama` (optional) | Test against open-weights models locally |
| SQL execution sandbox | `duckdb` | Zero-config, runs Spider/BIRD SQLite schemas in-process |
| Eval framework primitives | `inspect-ai` (UK AISI) | Open source, serious, well-designed |
| Experiment tracking | `mlflow` | Open source, runs locally, no SaaS lock-in |
| Data versioning | `dvc` | Open source, git-native |
| Stats | `scipy`, `numpy`, `statsmodels` | Bootstrapping, CIs, agreement metrics |
| Dashboard | `streamlit` | Open source, fast to iterate |
| Linting/formatting | `ruff` | Fast, opinionated |
| Testing | `pytest`, `pytest-asyncio`, `hypothesis` | Property tests for metrics |
| CI | GitHub Actions | Free for public repos |
| Datasets | Spider, BIRD-SQL | Standard benchmarks, recognized by recruiters |

**Models to evaluate (mix of closed and open):**
- Claude (Sonnet, Opus, Haiku — current generation)
- GPT-4o, GPT-4o-mini
- Llama 3.3 70B (via Groq or local Ollama)
- Qwen 2.5 Coder 32B (via Ollama)
- DeepSeek Coder V3 (via API or local)

The user supplies API keys via `.env`. The harness must gracefully skip models without keys and document which were run in every report.

---

## Repository Layout

```
evalforge/
├── CLAUDE.md                   # This file
├── README.md                   # Public-facing, results-first
├── METHODOLOGY.md              # How the eval works, why we trust it
├── pyproject.toml
├── uv.lock
├── .env.example
├── .pre-commit-config.yaml
├── .github/workflows/
│   ├── tests.yml
│   └── eval-regression.yml     # Runs eval on PRs, comments deltas
├── data/
│   ├── README.md               # How to fetch datasets (DVC or scripts)
│   ├── spider/                 # Tracked by DVC, not committed
│   ├── bird/                   # Tracked by DVC, not committed
│   └── adversarial/            # Hand-curated, committed
├── src/evalforge/
│   ├── __init__.py
│   ├── config.py               # Pydantic settings
│   ├── execution/
│   │   ├── sandbox.py          # DuckDB-backed SQL executor
│   │   └── compare.py          # Result-set equivalence
│   ├── adapters/
│   │   ├── base.py             # Abstract ModelAdapter
│   │   └── litellm_adapter.py  # Concrete adapter
│   ├── data/
│   │   ├── loaders.py          # Spider, BIRD loaders
│   │   ├── schema.py           # Pydantic models for examples
│   │   └── adversarial.py      # Adversarial test generators
│   ├── metrics/
│   │   ├── execution.py        # execution accuracy
│   │   ├── exact_match.py      # set-based exact match
│   │   ├── component.py        # SQL clause-level matching
│   │   └── agreement.py        # Cohen's kappa, Krippendorff's alpha
│   ├── judges/
│   │   ├── base.py
│   │   ├── prompts.py          # Versioned judge prompts
│   │   └── calibration.py      # Calibrate vs gold human labels
│   ├── runner/
│   │   ├── orchestrator.py     # Async batch runner
│   │   ├── cache.py            # Disk-backed result cache
│   │   └── tracking.py         # MLflow integration
│   ├── stats/
│   │   ├── bootstrap.py        # Bootstrapped CIs
│   │   └── pareto.py           # Cost/latency/quality frontiers
│   └── reporting/
│       ├── dashboard.py        # Streamlit app
│       ├── html_report.py      # Static HTML reports
│       └── pr_comment.py       # GitHub Action commenter
├── tests/
│   ├── unit/
│   ├── integration/
│   └── property/               # Hypothesis-based tests
├── configs/
│   ├── default.yaml
│   └── experiments/            # Per-experiment overrides
├── notebooks/
│   └── analysis/               # Exploratory analysis only, not load-bearing
└── results/                    # Generated reports, gitignored
```

---

## Conventions

**Code style.** `ruff format` + `ruff check`. Type hints everywhere. Pydantic for all data contracts that cross module boundaries.

**Testing.** Every metric and every judge has both unit tests and property tests. `pytest -m fast` runs in <10s and is the default in pre-commit. `pytest -m integration` exercises real model calls and runs only in CI with secrets.

**Determinism.** Every entry point takes a `seed`. Async runners record the order in which results arrive but report results sorted by example ID. No wall-clock-dependent behavior in tests.

**Async.** All model calls go through `litellm` async APIs. Concurrency is bounded by a semaphore configured per provider (rate limit aware).

**Caching.** Every model response is hashed by `(model, prompt, temperature, seed)` and cached to disk. Re-runs are free. Cache invalidation is explicit via a CLI flag, never silent.

**Cost tracking.** Every call records input/output tokens and computed cost. Reports always include cost.

**Secrets.** Never logged. `.env` is gitignored. CI uses repo secrets.

**Commits.** Conventional Commits format (`feat:`, `fix:`, `docs:`, `chore:`, `test:`).

---

## Skills to Use

This repo is built with [Superpowers](https://github.com/obra/superpowers) (open source, by Jesse Vincent). The following skills should activate automatically — when they don't, invoke them explicitly:

- **`brainstorming`** — Before any non-trivial feature, refine the design through questions before writing code.
- **`writing-plans`** — Break work into 2–5 minute tasks with exact file paths and verification steps.
- **`test-driven-development`** — RED → GREEN → REFACTOR. Failing test before any implementation.
- **`systematic-debugging`** — Four-phase root cause process when something breaks.
- **`verification-before-completion`** — Don't claim "done" without running the verification step.
- **`using-git-worktrees`** — One worktree per phase to keep main green.
- **`subagent-driven-development`** — Dispatch independent tasks to subagents for parallel progress.

Slash commands provided by Superpowers:
- `/superpowers:brainstorm` — Start design refinement.
- `/superpowers:write-plan` — Generate the task plan from an approved design.
- `/superpowers:execute-plan` — Hand off to subagents.

---

## Hard Rules ("Don'ts")

1. **Never use a closed-source eval framework as a dependency.** If a SaaS-only tool is the easiest option, write the open-source equivalent — that's the point of this project.
2. **Never report a metric without a confidence interval.** A single number is a lie of precision.
3. **Never ship an LLM-as-judge without a calibration set.** Judges are noisy; the README must show judge-vs-human agreement.
4. **Never silently skip examples that error.** Errored examples are first-class results and appear in reports.
5. **Never commit data files >1 MB.** Use DVC or download scripts.
6. **Never hardcode secrets, even in tests.** Use fixtures and `.env.example`.
7. **Don't generalize prematurely.** Build for text-to-SQL first; the abstractions emerge from the second domain, not the first.
8. **Don't bypass the cache without a reason.** Every cache miss costs money.

---

## Definition of Done (per phase)

A phase is complete only when **all** of the following hold:

- [ ] All new code has unit tests (>90% line coverage on touched files).
- [ ] `ruff check` and `ruff format --check` are clean.
- [ ] `pytest -m fast` passes.
- [ ] If the phase produces a user-facing artifact (CLI command, dashboard view, report), there is a screenshot or recorded run in the PR description.
- [ ] `README.md` is updated if behavior changed.
- [ ] A short entry is appended to `CHANGELOG.md`.

---

## Headline Result Targets (for the README)

By the time the project is "done", the README opens with:

- A table comparing 5+ models on Spider dev set with bootstrapped 95% CIs for execution accuracy.
- A cost/quality Pareto plot (matplotlib SVG, not a screenshot).
- A judge-vs-human agreement table (Cohen's kappa) demonstrating the LLM-judge is trustworthy.
- A regression-detection demo: a deliberately-broken prompt fails the CI eval gate.

If any of those four artifacts is missing or unconvincing, the project is not done.

---

## How to Talk to the User

The user (the maintainer) is building this as a portfolio project to demonstrate LLMOps/eval competence. Optimize for:
- **Honesty over enthusiasm.** If a metric is noisy, say so. If a model is bad at something, show it.
- **Engineering depth over breadth.** Better to do five things rigorously than fifteen sloppily.
- **Recruiter-readable output.** Every PR should produce something a hiring manager could open and understand in 30 seconds.
