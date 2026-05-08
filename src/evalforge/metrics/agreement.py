"""Inter-rater agreement metrics for LLM-as-judge calibration.

Cohen's kappa is the headline number — it corrects naive percent
agreement for chance agreement, which matters when one class dominates
(e.g., 80% of examples are correct). Percent agreement and the
false-positive / false-negative breakdowns are diagnostic, not summary.

Abstention handling: judges are allowed to return ``None`` (parse
failure, ensemble tie). We drop abstentions before computing kappa and
report the abstention rate alongside; treating abstention as
``False`` would silently bias the agreement number toward 0 and is the
classic methodological mistake the calibration step exists to prevent.

Degenerate inputs:

- Empty paired set → ``JudgeAgreement(kappa=nan, percent_agreement=nan, ...)``.
- Constant labels (e.g. all True) → kappa is undefined (denominator is
  0); we report ``nan`` and let the caller decide what to do. The
  calibration script should warn the user and recommend rebalancing
  the calibration set.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict


class JudgeAgreement(BaseModel):
    """Summary of one judge's agreement against human labels."""

    n_total: int
    n_paired: int
    n_abstained: int
    percent_agreement: float
    kappa: float
    false_positive_rate: float
    false_negative_rate: float

    model_config = ConfigDict(frozen=True)


def cohens_kappa(rater1: Sequence[bool], rater2: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters of equal length.

    Returns ``nan`` when chance agreement is 1.0 (both raters
    deterministic and unanimous), as the metric is undefined there.
    """
    if len(rater1) != len(rater2):
        raise ValueError(
            f"rater1 and rater2 must have equal length; got {len(rater1)} vs {len(rater2)}"
        )
    n = len(rater1)
    if n == 0:
        return math.nan

    n_agree = sum(a == b for a, b in zip(rater1, rater2, strict=True))
    p_o = n_agree / n

    p1_pos = sum(1 for a in rater1 if a) / n
    p1_neg = 1.0 - p1_pos
    p2_pos = sum(1 for b in rater2 if b) / n
    p2_neg = 1.0 - p2_pos
    p_e = p1_pos * p2_pos + p1_neg * p2_neg

    denom = 1.0 - p_e
    if denom < 1e-12:
        return math.nan
    return (p_o - p_e) / denom


def evaluate_judge(
    judge_labels: Sequence[bool | None],
    human_labels: Sequence[bool],
) -> JudgeAgreement:
    """Score a judge against human labels with abstention accounting.

    ``judge_labels`` may contain ``None`` for abstained examples; those
    pairs are excluded from kappa and percent agreement but counted in
    ``n_abstained``.
    """
    if len(judge_labels) != len(human_labels):
        raise ValueError(
            f"judge_labels and human_labels must have equal length; "
            f"got {len(judge_labels)} vs {len(human_labels)}"
        )

    paired_judge: list[bool] = []
    paired_human: list[bool] = []
    for j, h in zip(judge_labels, human_labels, strict=True):
        if j is None:
            continue
        paired_judge.append(j)
        paired_human.append(h)

    n_total = len(judge_labels)
    n_paired = len(paired_judge)
    n_abstained = n_total - n_paired

    if n_paired == 0:
        return JudgeAgreement(
            n_total=n_total,
            n_paired=0,
            n_abstained=n_abstained,
            percent_agreement=math.nan,
            kappa=math.nan,
            false_positive_rate=math.nan,
            false_negative_rate=math.nan,
        )

    pa = sum(j == h for j, h in zip(paired_judge, paired_human, strict=True)) / n_paired
    k = cohens_kappa(paired_judge, paired_human)

    n_human_pos = sum(1 for h in paired_human if h)
    n_human_neg = n_paired - n_human_pos
    fp = sum(1 for j, h in zip(paired_judge, paired_human, strict=True) if j and not h)
    fn = sum(1 for j, h in zip(paired_judge, paired_human, strict=True) if not j and h)
    fpr = fp / n_human_neg if n_human_neg else math.nan
    fnr = fn / n_human_pos if n_human_pos else math.nan

    return JudgeAgreement(
        n_total=n_total,
        n_paired=n_paired,
        n_abstained=n_abstained,
        percent_agreement=pa,
        kappa=k,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
    )
