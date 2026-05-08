"""Tests for JudgeVerdict and Judge ABC."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from evalforge.judges.base import Judge, JudgeVerdict


def _verdict(**overrides: object) -> JudgeVerdict:
    defaults: dict[str, object] = {
        "correct": True,
        "confidence": 0.85,
        "reasoning": "Result sets match.",
        "prompt_version": "zero_shot.v1",
        "judge_id": "gpt-4o-mini+zero_shot.v1",
        "raw_response": '{"correct": true, "reasoning": "Result sets match."}',
    }
    defaults.update(overrides)
    return JudgeVerdict(**defaults)


@pytest.mark.fast
def test_judge_verdict_round_trip() -> None:
    v = _verdict()
    assert JudgeVerdict.model_validate(v.model_dump()) == v


@pytest.mark.fast
def test_judge_verdict_correct_can_be_none() -> None:
    # Abstention path: parse failure or ensemble tie.
    v = _verdict(correct=None, reasoning="", confidence=None)
    assert v.correct is None


@pytest.mark.fast
def test_judge_verdict_is_frozen() -> None:
    v = _verdict()
    with pytest.raises(ValidationError):
        v.correct = False  # type: ignore[misc]


@pytest.mark.fast
def test_judge_verdict_defaults() -> None:
    v = JudgeVerdict(
        correct=True,
        prompt_version="zero_shot.v1",
        judge_id="x",
    )
    assert v.confidence is None
    assert v.reasoning == ""
    assert v.raw_response == ""


@pytest.mark.fast
def test_judge_is_abstract() -> None:
    assert inspect.isabstract(Judge)
    with pytest.raises(TypeError):
        Judge()  # type: ignore[abstract]


@pytest.mark.fast
def test_judge_method_is_abstractmethod() -> None:
    assert "judge" in Judge.__abstractmethods__
