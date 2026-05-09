"""Majority-vote ensemble across multiple judges.

The ensemble runs each constituent judge concurrently (``asyncio.gather``)
and combines their verdicts:

- Among non-abstaining verdicts, count ``True`` and ``False``. The
  majority class wins.
- On a tie among non-abstaining verdicts, ``tie_break`` decides:
  ``"abstain"`` (default; honest), ``"correct"`` (lenient), or
  ``"incorrect"`` (conservative).
- If *all* judges abstain, the ensemble abstains too.

The ensemble's ``JudgeVerdict.confidence`` is the fraction of
non-abstaining judges that agreed with the winning class —
intentionally NOT a calibrated probability. ``reasoning`` joins each
constituent judge's reasoning with its judge_id for traceability.
``raw_response`` is left empty (the per-judge raws live on the
constituents' verdicts; the ensemble doesn't keep them).

Tie-break choice is exposed because the right answer depends on what
you're measuring:

- ``"abstain"`` for calibration runs — keeps the kappa numbers honest.
- ``"incorrect"`` for headline accuracy reporting — minimizes false
  positives where the ensemble would otherwise vote ``correct`` on a
  knife-edge.
- ``"correct"`` for sensitivity-style analyses where missing a true
  positive is more costly than counting a borderline one.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from evalforge.judges.base import Judge, JudgeVerdict

TieBreak = Literal["abstain", "correct", "incorrect"]


class EnsembleJudge(Judge):
    """Majority-vote across N constituent judges, run concurrently."""

    def __init__(
        self,
        judges: list[Judge],
        *,
        tie_break: TieBreak = "abstain",
        ensemble_id: str | None = None,
    ) -> None:
        if not judges:
            raise ValueError("EnsembleJudge requires at least one constituent judge")
        self._judges = judges
        self._tie_break = tie_break
        self.judge_id = ensemble_id or "ensemble[" + "+".join(j.judge_id for j in judges) + "]"

    async def judge(
        self,
        *,
        question: str,
        gold_sql: str,
        predicted_sql: str,
        schema_text: str = "",
    ) -> JudgeVerdict:
        """Run constituent judges in parallel and resolve ties via ``tie_break``."""
        verdicts = await asyncio.gather(
            *[
                j.judge(
                    question=question,
                    gold_sql=gold_sql,
                    predicted_sql=predicted_sql,
                    schema_text=schema_text,
                )
                for j in self._judges
            ]
        )
        return _combine(verdicts, self._tie_break, self.judge_id)


def _combine(verdicts: list[JudgeVerdict], tie_break: TieBreak, ensemble_id: str) -> JudgeVerdict:
    n_correct = sum(1 for v in verdicts if v.correct is True)
    n_incorrect = sum(1 for v in verdicts if v.correct is False)
    n_voting = n_correct + n_incorrect

    reasoning = "; ".join(
        f"{v.judge_id}={_format_call(v.correct)}: {v.reasoning}" for v in verdicts
    )

    if n_voting == 0:
        return _verdict(None, 0.0, reasoning, ensemble_id)

    if n_correct > n_incorrect:
        return _verdict(True, n_correct / n_voting, reasoning, ensemble_id)
    if n_incorrect > n_correct:
        return _verdict(False, n_incorrect / n_voting, reasoning, ensemble_id)

    # Tie among non-abstaining verdicts.
    if tie_break == "correct":
        return _verdict(True, 0.5, reasoning, ensemble_id)
    if tie_break == "incorrect":
        return _verdict(False, 0.5, reasoning, ensemble_id)
    return _verdict(None, 0.5, reasoning, ensemble_id)


def _format_call(c: bool | None) -> str:
    if c is True:
        return "T"
    if c is False:
        return "F"
    return "?"


def _verdict(
    correct: bool | None,
    confidence: float,
    reasoning: str,
    ensemble_id: str,
) -> JudgeVerdict:
    return JudgeVerdict(
        correct=correct,
        confidence=confidence,
        reasoning=reasoning,
        prompt_version="ensemble",
        judge_id=ensemble_id,
        raw_response="",
    )
