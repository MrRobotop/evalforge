"""Unit tests for EvalExample and SchemaIntrospector."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge.data.schema import EvalExample

FIXTURE_DB = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"


def _example(**overrides: object) -> EvalExample:
    defaults: dict[str, object] = {
        "id": "spider_tiny_0001",
        "question": "How many users are there?",
        "db_id": "tiny",
        "gold_sql": "SELECT count(*) FROM users",
        "difficulty": "easy",
        "dataset_name": "spider",
        "evidence": None,
        "db_path": FIXTURE_DB,
    }
    defaults.update(overrides)
    return EvalExample(**defaults)


@pytest.mark.fast
def test_eval_example_round_trip() -> None:
    ex = _example()
    again = EvalExample.model_validate(ex.model_dump())
    assert again == ex


@pytest.mark.fast
def test_eval_example_rejects_unknown_dataset_name() -> None:
    with pytest.raises(ValidationError):
        _example(dataset_name="bogus")


@pytest.mark.fast
def test_eval_example_is_frozen() -> None:
    ex = _example()
    with pytest.raises(ValidationError):
        ex.question = "mutated"  # type: ignore[misc]


@pytest.mark.fast
def test_eval_example_evidence_optional() -> None:
    spider = _example()
    bird = _example(dataset_name="bird", id="bird_tiny_0001", evidence="hint!")
    assert spider.evidence is None
    assert bird.evidence == "hint!"
