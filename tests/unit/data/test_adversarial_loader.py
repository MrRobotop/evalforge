"""Tests for the adversarial-set loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalforge.data.adversarial import (
    CATEGORIES_DOCUMENTED,
    AdversarialExample,
    load_adversarial_set,
)

_SEED = Path(__file__).resolve().parents[2] / "fixtures" / "tiny_adversarial.jsonl"


@pytest.mark.fast
def test_load_seed_returns_five_typed_examples() -> None:
    examples = load_adversarial_set(_SEED)
    assert len(examples) == 5
    assert all(isinstance(e, AdversarialExample) for e in examples)


@pytest.mark.fast
def test_seed_examples_cover_distinct_categories() -> None:
    cats = {e.category for e in load_adversarial_set(_SEED)}
    # Five distinct categories — checks the seed exercises breadth, not depth.
    assert len(cats) == 5
    assert cats <= CATEGORIES_DOCUMENTED


@pytest.mark.fast
def test_seed_ids_are_unique() -> None:
    examples = load_adversarial_set(_SEED)
    ids = [e.id for e in examples]
    assert len(ids) == len(set(ids))


@pytest.mark.fast
def test_seed_examples_have_rationales() -> None:
    # The whole point of an adversarial set is that each example
    # documents *why* it's hard.
    for e in load_adversarial_set(_SEED):
        assert e.rationale.strip()


@pytest.mark.fast
def test_load_missing_path_raises_filenotfound(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="adversarial set not found"):
        load_adversarial_set(tmp_path / "nope.jsonl")


@pytest.mark.fast
def test_load_blank_lines_are_skipped(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    payload = {
        "id": "x_0001",
        "db_id": "x",
        "question": "q",
        "gold_sql": "SELECT 1",
        "category": "negation",
    }
    p.write_text("\n\n" + json.dumps(payload) + "\n\n\n")
    assert len(load_adversarial_set(p)) == 1


@pytest.mark.fast
def test_load_duplicate_ids_raises(tmp_path: Path) -> None:
    p = tmp_path / "dups.jsonl"
    payload = {
        "id": "x_0001",
        "db_id": "x",
        "question": "q",
        "gold_sql": "SELECT 1",
        "category": "negation",
    }
    p.write_text(json.dumps(payload) + "\n" + json.dumps(payload) + "\n")
    with pytest.raises(ValueError, match="duplicate id"):
        load_adversarial_set(p)


@pytest.mark.fast
def test_load_unknown_category_warns_once(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    payloads = [
        {
            "id": f"x_{i:04d}",
            "db_id": "x",
            "question": "q",
            "gold_sql": "SELECT 1",
            "category": "totally_novel_category",
        }
        for i in range(3)
    ]
    p.write_text("\n".join(json.dumps(pl) for pl in payloads))
    with pytest.warns(UserWarning, match="undocumented category") as caught:
        load_adversarial_set(p)
    # One warning per unknown category, not per example.
    assert sum(1 for w in caught if "undocumented category" in str(w.message)) == 1


@pytest.mark.fast
def test_seed_gold_queries_actually_execute() -> None:
    # Cross-phase integration: every seed example's gold_sql must execute
    # against the tiny.sqlite fixture without error. This is the same
    # guarantee the review CLI enforces for the real Spider set.
    from evalforge.execution import execute

    db_path = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"
    failures: list[tuple[str, str]] = []
    for ex in load_adversarial_set(_SEED):
        result = execute(db_path, ex.gold_sql, timeout_s=2.0)
        if result.error is not None:
            failures.append((ex.id, result.error))
    assert not failures, f"seed gold-SQL failures: {failures}"
