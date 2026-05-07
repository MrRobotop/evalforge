"""Unit tests for Spider + BIRD loaders."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from evalforge.data.loaders import load_spider_dev
from evalforge.data.schema import EvalExample

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
TINY_DB = FIXTURES / "tiny.sqlite"
TINY_SPIDER_JSON = FIXTURES / "tiny_spider_dev.json"
TINY_BIRD_JSON = FIXTURES / "tiny_bird_dev.json"


def _materialize_spider(root: Path) -> None:
    """Lay out a fake Spider directory under ``root``."""
    (root / "spider" / "database" / "tiny").mkdir(parents=True, exist_ok=True)
    shutil.copy(TINY_DB, root / "spider" / "database" / "tiny" / "tiny.sqlite")
    shutil.copy(TINY_SPIDER_JSON, root / "spider" / "dev.json")


def _materialize_bird(root: Path) -> None:
    (root / "bird" / "dev" / "dev_databases" / "tiny").mkdir(parents=True, exist_ok=True)
    shutil.copy(TINY_DB, root / "bird" / "dev" / "dev_databases" / "tiny" / "tiny.sqlite")
    shutil.copy(TINY_BIRD_JSON, root / "bird" / "dev" / "dev.json")


@pytest.mark.fast
def test_load_spider_dev_returns_three_typed_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_spider_dev()

    assert len(examples) == 3
    assert all(isinstance(e, EvalExample) for e in examples)
    assert {e.dataset_name for e in examples} == {"spider"}
    assert all(e.evidence is None for e in examples)
    assert {e.db_id for e in examples} == {"tiny"}
    assert all(e.db_path.exists() and e.db_path.is_file() for e in examples)


@pytest.mark.fast
def test_load_spider_dev_id_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import re

    _materialize_spider(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_spider_dev()
    for e in examples:
        assert re.fullmatch(r"spider_[a-z0-9_]+_\d{4}", e.id), f"bad id: {e.id}"


@pytest.mark.fast
def test_load_spider_dev_results_sorted_by_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_spider_dev()
    ids = [e.id for e in examples]
    assert ids == sorted(ids)
