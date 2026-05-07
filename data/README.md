# data/

This directory holds evaluation datasets. The Spider and BIRD dev sets are too large to commit and are managed via DVC or a download script (added in Phase 2).

## Layout

- `spider/` — Spider dev set + SQLite databases. **Not committed.** Fetch via `scripts/download_data.py` (Phase 2).
- `bird/` — BIRD dev set. **Not committed.** Fetch via `scripts/download_data.py` (Phase 2).
- `adversarial/` — Hand-curated adversarial examples. **Committed** (~40 examples, JSONL, ≪1 MB).
- `calibration/` — Human-labeled calibration set for judge agreement (Phase 5). **Committed.**

## Reproducing

Until Phase 2 lands, this directory only has the placeholder structure. After Phase 2:

```bash
uv run python scripts/download_data.py
```

is idempotent — safe to re-run.
