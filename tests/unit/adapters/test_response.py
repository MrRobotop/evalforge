"""Unit tests for ModelResponse and ModelAdapter."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from evalforge.adapters.base import ModelAdapter, ModelResponse


def _response(**overrides: object) -> ModelResponse:
    defaults: dict[str, object] = {
        "text": "hello",
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.000_006,
        "latency_ms": 12.5,
        "model_id": "gpt-4o-mini",
    }
    defaults.update(overrides)
    return ModelResponse(**defaults)


@pytest.mark.fast
def test_model_response_round_trip() -> None:
    r = _response(raw={"id": "abc", "n": 1})
    again = ModelResponse.model_validate(r.model_dump())
    assert again == r


@pytest.mark.fast
def test_model_response_defaults() -> None:
    r = _response()
    assert r.cached is False
    assert r.raw == {}


@pytest.mark.fast
def test_model_response_is_frozen() -> None:
    r = _response()
    with pytest.raises(ValidationError):
        r.text = "mutated"  # type: ignore[misc]


@pytest.mark.fast
def test_model_response_cost_can_be_none() -> None:
    r = _response(cost_usd=None)
    assert r.cost_usd is None


@pytest.mark.fast
def test_model_adapter_is_abstract() -> None:
    assert inspect.isabstract(ModelAdapter)
    with pytest.raises(TypeError):
        ModelAdapter()  # type: ignore[abstract]


@pytest.mark.fast
def test_model_adapter_complete_is_abstractmethod() -> None:
    assert "complete" in ModelAdapter.__abstractmethods__
