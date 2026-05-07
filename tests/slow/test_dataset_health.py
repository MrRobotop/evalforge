"""@pytest.mark.slow integration: every gold SQL parses + executes.

This is the first cross-phase integration test. It uses Phase-1's
``execute()`` against 50 randomly-sampled examples from each dataset
and asserts none of them errors. Run on demand:

    uv run pytest -m slow

The whole module is skipped if ``$EVALFORGE_DATA_ROOT/<dataset>/dev.json``
is absent.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pytest

from evalforge.data.loaders import load_bird_dev, load_spider_dev
from evalforge.execution import execute


def _data_root() -> Path:
    return Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data")).resolve()


_SPIDER_PRESENT = (_data_root() / "spider" / "dev.json").exists()
_BIRD_PRESENT = (_data_root() / "bird" / "dev" / "dev.json").exists()

_SAMPLE_SIZE = 50
_TIMEOUT_S = 10.0


@pytest.mark.slow
@pytest.mark.skipif(not _SPIDER_PRESENT, reason="Spider not installed")
def test_spider_gold_queries_execute() -> None:
    examples = load_spider_dev()
    sample = random.Random(42).sample(examples, min(_SAMPLE_SIZE, len(examples)))
    failures: list[tuple[str, str]] = []
    for ex in sample:
        result = execute(ex.db_path, ex.gold_sql, timeout_s=_TIMEOUT_S)
        if result.error is not None:
            failures.append((ex.id, result.error))
    assert not failures, (
        f"{len(failures)}/{len(sample)} Spider gold queries failed; first 5: {failures[:5]}"
    )


@pytest.mark.slow
@pytest.mark.skipif(not _BIRD_PRESENT, reason="BIRD not installed")
def test_bird_gold_queries_execute() -> None:
    examples = load_bird_dev()
    sample = random.Random(42).sample(examples, min(_SAMPLE_SIZE, len(examples)))
    failures: list[tuple[str, str]] = []
    for ex in sample:
        result = execute(ex.db_path, ex.gold_sql, timeout_s=_TIMEOUT_S)
        if result.error is not None:
            failures.append((ex.id, result.error))
    assert not failures, (
        f"{len(failures)}/{len(sample)} BIRD gold queries failed; first 5: {failures[:5]}"
    )
