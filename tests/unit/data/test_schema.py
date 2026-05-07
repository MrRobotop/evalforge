"""Unit tests for EvalExample and SchemaIntrospector."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from evalforge.data.schema import Column, EvalExample, SchemaIntrospector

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


@pytest.mark.fast
def test_introspector_lists_user_tables_alphabetical() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    assert insp.list_tables() == ["orders", "products", "users"]


@pytest.mark.fast
def test_introspector_excludes_sqlite_internal_tables() -> None:
    # tiny.sqlite has no sqlite_* tables but the filter should still apply.
    insp = SchemaIntrospector(FIXTURE_DB)
    tables = insp.list_tables()
    assert all(not t.startswith("sqlite_") for t in tables)


@pytest.mark.fast
def test_introspector_accepts_str_or_path() -> None:
    a = SchemaIntrospector(FIXTURE_DB).list_tables()
    b = SchemaIntrospector(str(FIXTURE_DB)).list_tables()
    assert a == b


@pytest.mark.fast
def test_column_dataclass_is_frozen() -> None:
    import dataclasses

    col = Column(name="id", type="INTEGER", nullable=False, primary_key=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        col.name = "other"  # type: ignore[misc]


@pytest.mark.fast
def test_introspector_lists_columns_in_declared_order() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    cols = insp.list_columns("users")
    assert [c.name for c in cols] == ["id", "name", "age"]


@pytest.mark.fast
def test_introspector_columns_capture_pk_and_nullable() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    cols = {c.name: c for c in insp.list_columns("users")}
    assert cols["id"].primary_key is True
    assert cols["name"].primary_key is False
    assert cols["name"].nullable is False  # NOT NULL
    assert cols["age"].nullable is True
    assert cols["id"].type == "INTEGER"
    assert cols["name"].type == "TEXT"


@pytest.mark.fast
def test_introspector_columns_for_text_pk() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    cols = {c.name: c for c in insp.list_columns("products")}
    assert cols["sku"].primary_key is True
    assert cols["sku"].type == "TEXT"


@pytest.mark.fast
def test_introspector_lists_foreign_keys_for_orders() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    fks = insp.list_foreign_keys("orders")
    # Order from PRAGMA is the order they were declared in.
    assert ("user_id", "users", "id") in fks
    assert ("sku", "products", "sku") in fks
    assert len(fks) == 2


@pytest.mark.fast
def test_introspector_no_foreign_keys_on_users() -> None:
    insp = SchemaIntrospector(FIXTURE_DB)
    assert insp.list_foreign_keys("users") == []
