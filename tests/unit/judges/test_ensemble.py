"""Tests for EnsembleJudge majority-vote behavior."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from evalforge.judges.base import Judge, JudgeVerdict
from evalforge.judges.ensemble import EnsembleJudge


@dataclass
class _CannedJudge(Judge):
    """Returns a fixed verdict regardless of inputs."""

    canned: bool | None
    judge_id: str = "canned"

    async def judge(
        self,
        *,
        question: str,
        gold_sql: str,
        predicted_sql: str,
        schema_text: str = "",
    ) -> JudgeVerdict:
        return JudgeVerdict(
            correct=self.canned,
            confidence=0.5,
            reasoning=f"canned={self.canned}",
            prompt_version="canned.v1",
            judge_id=self.judge_id,
        )


_KW = {
    "question": "q",
    "gold_sql": "SELECT 1",
    "predicted_sql": "SELECT 1",
}


@pytest.mark.fast
async def test_unanimous_correct() -> None:
    e = EnsembleJudge(
        [_CannedJudge(True, "j1"), _CannedJudge(True, "j2"), _CannedJudge(True, "j3")]
    )
    v = await e.judge(**_KW)
    assert v.correct is True
    assert v.confidence == 1.0


@pytest.mark.fast
async def test_unanimous_incorrect() -> None:
    e = EnsembleJudge(
        [_CannedJudge(False, "j1"), _CannedJudge(False, "j2"), _CannedJudge(False, "j3")]
    )
    v = await e.judge(**_KW)
    assert v.correct is False
    assert v.confidence == 1.0


@pytest.mark.fast
async def test_majority_wins_with_three_judges() -> None:
    e = EnsembleJudge(
        [_CannedJudge(True, "j1"), _CannedJudge(True, "j2"), _CannedJudge(False, "j3")]
    )
    v = await e.judge(**_KW)
    assert v.correct is True
    assert v.confidence == pytest.approx(2 / 3)


@pytest.mark.fast
async def test_two_way_tie_default_abstain() -> None:
    e = EnsembleJudge([_CannedJudge(True, "j1"), _CannedJudge(False, "j2")])
    v = await e.judge(**_KW)
    assert v.correct is None
    assert v.confidence == 0.5


@pytest.mark.fast
async def test_two_way_tie_break_correct() -> None:
    e = EnsembleJudge([_CannedJudge(True, "j1"), _CannedJudge(False, "j2")], tie_break="correct")
    v = await e.judge(**_KW)
    assert v.correct is True
    assert v.confidence == 0.5


@pytest.mark.fast
async def test_two_way_tie_break_incorrect() -> None:
    e = EnsembleJudge([_CannedJudge(True, "j1"), _CannedJudge(False, "j2")], tie_break="incorrect")
    v = await e.judge(**_KW)
    assert v.correct is False


@pytest.mark.fast
async def test_abstaining_judge_excluded_from_vote() -> None:
    # j1 abstains, j2 says correct → ensemble says correct (no tie).
    e = EnsembleJudge([_CannedJudge(None, "j1"), _CannedJudge(True, "j2")])
    v = await e.judge(**_KW)
    assert v.correct is True


@pytest.mark.fast
async def test_all_abstain_ensemble_abstains() -> None:
    e = EnsembleJudge([_CannedJudge(None, "j1"), _CannedJudge(None, "j2")])
    v = await e.judge(**_KW)
    assert v.correct is None
    assert v.confidence == 0.0


@pytest.mark.fast
async def test_reasoning_carries_each_judge_id_and_call() -> None:
    e = EnsembleJudge([_CannedJudge(True, "j1"), _CannedJudge(False, "j2")])
    v = await e.judge(**_KW)
    assert "j1=T" in v.reasoning
    assert "j2=F" in v.reasoning


@pytest.mark.fast
async def test_judge_id_includes_constituents_by_default() -> None:
    e = EnsembleJudge([_CannedJudge(True, "alpha"), _CannedJudge(True, "beta")])
    assert "alpha" in e.judge_id and "beta" in e.judge_id


@pytest.mark.fast
async def test_custom_ensemble_id_overrides() -> None:
    e = EnsembleJudge([_CannedJudge(True, "alpha")], ensemble_id="my-ensemble")
    assert e.judge_id == "my-ensemble"


@pytest.mark.fast
def test_empty_judges_list_raises() -> None:
    with pytest.raises(ValueError, match="at least one"):
        EnsembleJudge([])
