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
