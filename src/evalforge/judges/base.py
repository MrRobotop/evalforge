"""Judge contracts for LLM-as-judge evaluation.

A *judge* takes a (question, gold_sql, predicted_sql, schema_text) tuple
and returns a ``JudgeVerdict``. The verdict carries:

- ``correct``: ``True`` / ``False`` / ``None``. ``None`` means the judge
  abstained (parse failure on the LLM's response, ensemble tie, etc.).
  Aggregators must distinguish abstentions from disagreements; treating
  abstentions as ``False`` would silently bias agreement metrics.
- ``confidence``: optional self-reported confidence in [0, 1]. Many
  judges don't produce a confidence; this stays ``None`` when absent.
- ``reasoning``: free-form rationale (one or two sentences). For the
  HTML report and for surfacing high-disagreement examples in error
  analysis. Required when ``correct`` is non-None.
- ``prompt_version``: the *exact* prompt template used (e.g.
  ``"zero_shot.v1"``). When kappa shifts after a prompt edit, this is
  what makes attribution possible.
- ``judge_id``: a string identifying this specific judge config
  (typically ``"<model_id>+<prompt_version>"``).
- ``raw_response``: the full LLM response text. Useful for debugging
  parse failures; never used to compute scores.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict


class JudgeVerdict(BaseModel):
    """One judge's call on one (predicted, gold) pair."""

    correct: bool | None
    confidence: float | None = None
    reasoning: str = ""
    prompt_version: str
    judge_id: str
    raw_response: str = ""

    model_config = ConfigDict(frozen=True)


class Judge(ABC):
    """Async judge interface."""

    judge_id: str

    @abstractmethod
    async def judge(
        self,
        *,
        question: str,
        gold_sql: str,
        predicted_sql: str,
        schema_text: str = "",
    ) -> JudgeVerdict:
        """Return a verdict on whether ``predicted_sql`` answers ``question``.

        ``correct=None`` means the judge abstained (preferred over a
        guess when the model is unsure)."""
