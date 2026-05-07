"""Unit tests for Spider + BIRD loaders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from evalforge.data.loaders import load_bird_dev, load_spider_dev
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


@pytest.mark.fast
def test_load_spider_dev_raises_when_root_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # tmp_path is empty — no spider/ subdir.
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.raises(FileNotFoundError) as exc_info:
        load_spider_dev()

    msg = str(exc_info.value)
    assert "spider" in msg
    assert "download_data" in msg


@pytest.mark.fast
def test_load_spider_dev_skips_examples_with_missing_db_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    # Sabotage: rewrite dev.json to point one entry at a nonexistent db_id.
    dev_json = tmp_path / "spider" / "dev.json"
    data = json.loads(dev_json.read_text())
    data[0]["db_id"] = "ghost_db"
    dev_json.write_text(json.dumps(data))
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.warns(UserWarning, match="db file missing"):
        examples = load_spider_dev()

    assert len(examples) == 2  # one was skipped
    assert all(e.db_id == "tiny" for e in examples)


@pytest.mark.fast
def test_load_spider_dev_skips_examples_with_empty_gold_sql(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    dev_json = tmp_path / "spider" / "dev.json"
    data = json.loads(dev_json.read_text())
    data[0]["query"] = "   "
    dev_json.write_text(json.dumps(data))
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.warns(UserWarning, match="empty gold SQL"):
        examples = load_spider_dev()

    assert len(examples) == 2
    assert all(e.db_id == "tiny" for e in examples)


@pytest.mark.fast
def test_load_bird_dev_returns_three_typed_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_bird(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    examples = load_bird_dev()

    assert len(examples) == 3
    assert {e.dataset_name for e in examples} == {"bird"}
    assert all(e.evidence and e.evidence.strip() for e in examples), (
        "BIRD examples should populate evidence"
    )


@pytest.mark.fast
def test_load_bird_dev_id_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import re

    _materialize_bird(tmp_path)
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    for e in load_bird_dev():
        assert re.fullmatch(r"bird_[a-z0-9_]+_\d{4}", e.id), f"bad id: {e.id}"


@pytest.mark.fast
def test_load_bird_dev_raises_when_root_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.raises(FileNotFoundError) as exc_info:
        load_bird_dev()

    assert "bird" in str(exc_info.value)


@pytest.mark.fast
def test_load_spider_dev_skips_examples_with_missing_db_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    dev_json = tmp_path / "spider" / "dev.json"
    data = json.loads(dev_json.read_text())
    data[0]["db_id"] = ""  # blank db_id
    dev_json.write_text(json.dumps(data))
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.warns(UserWarning, match="missing db_id"):
        examples = load_spider_dev()

    assert len(examples) == 2


@pytest.mark.fast
def test_load_spider_dev_skips_examples_with_empty_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _materialize_spider(tmp_path)
    dev_json = tmp_path / "spider" / "dev.json"
    data = json.loads(dev_json.read_text())
    data[0]["question"] = "   "
    dev_json.write_text(json.dumps(data))
    monkeypatch.setenv("EVALFORGE_DATA_ROOT", str(tmp_path))

    with pytest.warns(UserWarning, match="empty question"):
        examples = load_spider_dev()

    assert len(examples) == 2
