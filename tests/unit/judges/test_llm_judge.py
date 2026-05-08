"""Unit tests for LLMJudge — model adapter is stubbed; no real network."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from evalforge.adapters.base import ModelAdapter, ModelResponse
from evalforge.judges.llm_judge import LLMJudge
from evalforge.judges.prompts import RUBRIC_V1, ZERO_SHOT_V1


@dataclass
class _StubAdapter(ModelAdapter):
    """Records the most recent (prompt, system) pair; returns a fixed text."""

    text: str
    model_id: str = "stub-model"
    last_prompt: str = ""
    last_system: str | None = None
    last_temperature: float | None = None

    async def complete(  # type: ignore[override]
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
    ) -> ModelResponse:
        self.last_prompt = prompt
        self.last_system = system
        self.last_temperature = temperature
        return ModelResponse(
            text=self.text,
            input_tokens=10,
            output_tokens=10,
            cost_usd=0.0,
            latency_ms=1.0,
            model_id=self.model_id,
        )


_EXAMPLE_KW = {
    "question": "How many users are there?",
    "gold_sql": "SELECT count(*) FROM users",
    "predicted_sql": "SELECT count(*) FROM users",
    "schema_text": 'CREATE TABLE "users" ("id" INTEGER PRIMARY KEY);',
}


@pytest.mark.fast
async def test_judge_id_is_model_plus_prompt_version() -> None:
    adapter = _StubAdapter(text='{"correct": true, "reasoning": ""}')
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    assert judge.judge_id == "stub-model+zero_shot.v1"


@pytest.mark.fast
async def test_successful_parse_returns_correct_true() -> None:
    adapter = _StubAdapter(
        text='{"correct": true, "confidence": 0.9, "reasoning": "Same scalar count."}'
    )
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is True
    assert verdict.confidence == 0.9
    assert "scalar" in verdict.reasoning
    assert verdict.prompt_version == "zero_shot.v1"
    assert verdict.judge_id == "stub-model+zero_shot.v1"


@pytest.mark.fast
async def test_successful_parse_returns_correct_false() -> None:
    adapter = _StubAdapter(
        text='{"correct": false, "confidence": 0.95, "reasoning": "Different filter."}'
    )
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is False


@pytest.mark.fast
async def test_judge_calls_adapter_with_temperature_zero_and_correct_system() -> None:
    adapter = _StubAdapter(text='{"correct": true, "reasoning": ""}')
    judge = LLMJudge(adapter=adapter, prompt=RUBRIC_V1)
    await judge.judge(**_EXAMPLE_KW)
    assert adapter.last_temperature == 0.0
    assert adapter.last_system == RUBRIC_V1.system
    # The user message contains the rendered prompt fields.
    assert _EXAMPLE_KW["question"] in adapter.last_prompt
    assert _EXAMPLE_KW["gold_sql"] in adapter.last_prompt


@pytest.mark.fast
async def test_unparseable_response_abstains_with_raw_preserved() -> None:
    adapter = _StubAdapter(text="I think it's correct, mostly?")
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is None
    assert verdict.raw_response == "I think it's correct, mostly?"
    assert "parse-abstain" in verdict.reasoning


@pytest.mark.fast
async def test_json_in_markdown_fences_is_recovered() -> None:
    adapter = _StubAdapter(
        text='```json\n{"correct": true, "reasoning": "ok"}\n```',
    )
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is True


@pytest.mark.fast
async def test_json_with_surrounding_text_is_recovered() -> None:
    adapter = _StubAdapter(
        text='Sure! Here you go: {"correct": false, "reasoning": "wrong filter"} (end)'
    )
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is False


@pytest.mark.fast
async def test_correct_field_missing_abstains() -> None:
    adapter = _StubAdapter(text='{"reasoning": "no verdict"}')
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is None


@pytest.mark.fast
async def test_correct_field_not_bool_abstains() -> None:
    # Some models return "yes"/"no" or 1/0 instead of true/false.
    adapter = _StubAdapter(text='{"correct": "yes", "reasoning": "ok"}')
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is None
    assert "not bool" in verdict.reasoning


@pytest.mark.fast
async def test_confidence_normalized_to_float() -> None:
    adapter = _StubAdapter(text='{"correct": true, "confidence": 1, "reasoning": "ok"}')
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.confidence == 1.0
    assert isinstance(verdict.confidence, float)


@pytest.mark.fast
async def test_confidence_missing_stays_none() -> None:
    adapter = _StubAdapter(text='{"correct": true, "reasoning": "ok"}')
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.confidence is None


@pytest.mark.fast
async def test_confidence_garbage_falls_back_to_none() -> None:
    adapter = _StubAdapter(text='{"correct": true, "confidence": "high", "reasoning": "ok"}')
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.confidence is None


@pytest.mark.fast
async def test_reasoning_non_string_falls_back_to_empty() -> None:
    adapter = _StubAdapter(
        text='{"correct": true, "confidence": 0.5, "reasoning": ["bullet", "list"]}'
    )
    judge = LLMJudge(adapter=adapter, prompt=ZERO_SHOT_V1)
    verdict = await judge.judge(**_EXAMPLE_KW)
    assert verdict.correct is True
    assert verdict.reasoning == ""
