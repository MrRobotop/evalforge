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
