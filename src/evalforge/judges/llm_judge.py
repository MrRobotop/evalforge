"""Concrete LLM judge backed by a ``ModelAdapter``.

The judge:

1. Renders a versioned prompt (system + user) with the example fields.
2. Calls the underlying model adapter at ``temperature=0.0`` for
   reproducibility.
3. Parses the model's JSON response into a ``JudgeVerdict``.

Parse failures and out-of-contract responses produce an *abstaining*
verdict (``correct=None``) with the original LLM output preserved in
``raw_response``. We never fall back to a default class — that would
silently bias agreement metrics. Aggregators downstream see the
abstention and can route the example to a different judge or to human
review.

Defensive JSON extraction: some models occasionally wrap the JSON in
markdown ``json`` fences despite the prompt forbidding it. The parser
tries strict ``json.loads`` first, then a ``re``-based fence-stripping
fallback before giving up.
"""

from __future__ import annotations

import json
import re
from typing import Any

from evalforge.adapters.base import ModelAdapter
from evalforge.judges.base import Judge, JudgeVerdict
from evalforge.judges.prompts import JudgePrompt

_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class LLMJudge(Judge):
    """One judge = one (model adapter, prompt template) pair."""

    def __init__(self, *, adapter: ModelAdapter, prompt: JudgePrompt) -> None:
        self._adapter = adapter
        self._prompt = prompt
        self.judge_id = f"{adapter.model_id}+{prompt.version}"

    async def judge(
        self,
        *,
        question: str,
        gold_sql: str,
        predicted_sql: str,
        schema_text: str = "",
    ) -> JudgeVerdict:
        """Call the underlying model with the configured prompt and parse a verdict."""
        user_message = self._prompt.render(
            question=question,
            gold_sql=gold_sql,
            predicted_sql=predicted_sql,
            schema_text=schema_text,
        )
        response = await self._adapter.complete(
            user_message,
            system=self._prompt.system,
            temperature=0.0,
        )
        return _parse_verdict(
            response_text=response.text,
            judge_id=self.judge_id,
            prompt_version=self._prompt.version,
        )


def _parse_verdict(*, response_text: str, judge_id: str, prompt_version: str) -> JudgeVerdict:
    """Extract a JudgeVerdict from the model's text output, abstaining on failure."""
    payload = _extract_json(response_text)
    if payload is None:
        return _abstain(response_text, judge_id, prompt_version, reason="not parseable as JSON")

    correct = payload.get("correct")
    if not isinstance(correct, bool):
        return _abstain(
            response_text,
            judge_id,
            prompt_version,
            reason=f"'correct' missing or not bool (got {type(correct).__name__})",
        )

    confidence = payload.get("confidence")
    if confidence is not None and not isinstance(confidence, (int, float)):
        confidence = None
    elif isinstance(confidence, bool):
        # bool is a subclass of int; treat as missing.
        confidence = None
    else:
        confidence = float(confidence) if confidence is not None else None

    reasoning = payload.get("reasoning", "")
    if not isinstance(reasoning, str):
        reasoning = ""

    return JudgeVerdict(
        correct=correct,
        confidence=confidence,
        reasoning=reasoning,
        prompt_version=prompt_version,
        judge_id=judge_id,
        raw_response=response_text,
    )


def _extract_json(text: str) -> dict[str, Any] | None:
    """Try strict parse, then fence-strip, then bracket-extract."""
    for candidate in _candidates(text):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _candidates(text: str) -> list[str]:
    text = text.strip()
    out = [text]
    fence = _FENCE.match(text)
    if fence:
        out.append(fence.group(1).strip())
    obj = _OBJECT.search(text)
    if obj:
        out.append(obj.group(0).strip())
    return out


def _abstain(
    response_text: str, judge_id: str, prompt_version: str, *, reason: str
) -> JudgeVerdict:
    return JudgeVerdict(
        correct=None,
        confidence=None,
        reasoning=f"[parse-abstain: {reason}]",
        prompt_version=prompt_version,
        judge_id=judge_id,
        raw_response=response_text,
    )
