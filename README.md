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

## CI: regression detection on every PR

Every pull request runs two GitHub Actions workflows:

- **`tests.yml`** — ruff + the fast unit suite. Has to be green to merge.
- **`eval-regression.yml`** — runs the **regression gate**: compares a
  candidate run against a committed baseline JSONL using a paired
  McNemar test (binary metrics) or a paired bootstrap (continuous),
  then upserts a verdict comment on the PR. Exit code 1 blocks the
  merge. The workflow also has a `regression-demo` job that runs the
  gate against a deliberately-regressed candidate fixture and
  asserts the gate exits 1 — proof the gate actually catches what
  it should.

The verdict is conservative: any model regressing fails the run
(false positives are cheaper than missed regressions in CI). The PR
comment shows per-model deltas (paired n, baseline vs candidate
mean, signed delta in pp, p-value or 95% CI, verdict pill), a
movers section listing newly-failed and newly-passed example counts
per model, and a footer disclosing the threshold + alpha so reviewers
know exactly what "regression" means here.

A regression check can also be run locally:

```bash
uv run evalforge regression-gate \
    --baseline baselines/ci_smoke.jsonl \
    --candidate tests/fixtures/ci_regression_demo.jsonl \
    --baseline-label main --candidate-label demo \
    --comment-out comment.md
```

To bound spend on real-model runs, the orchestrator accepts a cost
guardrail that aborts mid-run when cumulative spend crosses a limit:

```bash
uv run evalforge run --config configs/experiments/baseline.yaml \
    --max-cost-usd 5.00
```

See `CONTRIBUTING.md` for how to update the baseline after a known-
good main merge.

## License

MIT. See `LICENSE` (added in a later phase).
