"""Tests for the versioned judge prompt templates."""

from __future__ import annotations

import pytest

from evalforge.judges.prompts import (
    ALL_PROMPTS,
    FEW_SHOT_V1,
    RUBRIC_V1,
    ZERO_SHOT_V1,
    JudgePrompt,
)

_RENDER_KWARGS = {
    "question": "How many users are there?",
    "gold_sql": "SELECT count(*) FROM users",
    "predicted_sql": "SELECT count(1) FROM users",
    "schema_text": 'CREATE TABLE "users" ("id" INTEGER PRIMARY KEY);',
}


@pytest.mark.fast
@pytest.mark.parametrize("prompt", [ZERO_SHOT_V1, RUBRIC_V1, FEW_SHOT_V1])
def test_render_contains_all_substitutions(prompt: JudgePrompt) -> None:
    rendered = prompt.render(**_RENDER_KWARGS)
    assert _RENDER_KWARGS["question"] in rendered
    assert _RENDER_KWARGS["gold_sql"] in rendered
    assert _RENDER_KWARGS["predicted_sql"] in rendered
    assert _RENDER_KWARGS["schema_text"] in rendered


@pytest.mark.fast
def test_omitted_schema_text_renders_placeholder() -> None:
    out = ZERO_SHOT_V1.render(
        question="q",
        gold_sql="g",
        predicted_sql="p",
    )
    assert "(schema omitted)" in out


@pytest.mark.fast
@pytest.mark.parametrize("prompt", [ZERO_SHOT_V1, RUBRIC_V1, FEW_SHOT_V1])
def test_system_message_specifies_json_output_contract(prompt: JudgePrompt) -> None:
    # The parser depends on three specific keys.
    assert "correct" in prompt.system
    assert "confidence" in prompt.system
    assert "reasoning" in prompt.system
    assert "JSON" in prompt.system or "json" in prompt.system


@pytest.mark.fast
@pytest.mark.parametrize("prompt", [ZERO_SHOT_V1, RUBRIC_V1, FEW_SHOT_V1])
def test_versions_are_distinct_and_well_formed(prompt: JudgePrompt) -> None:
    # Version string carries a dotted suffix so the registry can split
    # name vs version cleanly: "zero_shot.v1".
    assert "." in prompt.version
    assert prompt.version.split(".")[-1].startswith("v")


@pytest.mark.fast
def test_prompts_distinguishable_by_system_content() -> None:
    # Rubric and few-shot embed extra material on top of zero-shot.
    assert len(RUBRIC_V1.system) > len(ZERO_SHOT_V1.system)
    assert len(FEW_SHOT_V1.system) > len(RUBRIC_V1.system)


@pytest.mark.fast
def test_all_prompts_registered() -> None:
    assert set(ALL_PROMPTS.keys()) == {"zero_shot.v1", "rubric.v1", "few_shot.v1"}
    for v, p in ALL_PROMPTS.items():
        assert p.version == v


@pytest.mark.fast
def test_judge_prompt_is_frozen() -> None:
    from dataclasses import FrozenInstanceError

    p = JudgePrompt(version="x.v1", system="s", user_template="u")
    with pytest.raises(FrozenInstanceError):
        p.system = "y"  # type: ignore[misc]
