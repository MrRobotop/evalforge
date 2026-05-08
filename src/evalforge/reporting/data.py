"""Pure-function data layer for the Streamlit dashboard.

Pages depend only on functions in this module. Pages contain layout
and widgets; this module contains the *aggregations* whose numbers
the dashboard displays. Unit tests cover this module fully — pages
themselves get only import smoke tests.

Three principles guide the API shape:

1. **Honest method labels.** Every CI carries the method that
   produced it (``"percentile_bootstrap"``, ``"wilson_score"``)
   so the dashboard can render the label alongside every interval.
2. **Paired-or-fail comparison.** ``compare_models`` requires that
   both arms scored the same ``example_id``s; partial-overlap raises
   so the dashboard can refuse to render a paired test on
   non-paired data instead of silently falling back to unpaired.
3. **Small-n warnings are first-class.** Aggregation functions
   return ``ModelMetricSummary`` with both the mean+CI *and* the
   sample size, so the renderer can show ``"n=8 (small)"`` when
   appropriate.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evalforge.runner.result import Result
from evalforge.stats.bootstrap import CIResult, bootstrap_ci, wilson_ci
from evalforge.stats.paired import (
    McNemarResult,
    PairedDiffResult,
    mcnemar_test,
    paired_bootstrap_diff,
)

SMALL_N_THRESHOLD = 30


def load_results_jsonl(path: Path | str) -> list[Result]:
    """Read a results JSONL written by Phase-7 ``write_results_jsonl``.

    Returns a list of ``Result`` objects. Blank lines are skipped.
    Raises ``FileNotFoundError`` early so the dashboard surfaces a
    clear error rather than a quiet empty list.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"results JSONL not found at {p}")

    results: list[Result] = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        results.append(Result.model_validate(json.loads(line)))
    return results


class ModelMetricSummary(BaseModel):
    """One ``(model_id, metric_name)`` summary row for the Overview page."""

    model_id: str
    metric_name: str
    n: int
    mean: float
    lo: float
    hi: float
    method: str
    is_small_sample: bool

    model_config = ConfigDict(frozen=True)


def is_binary_metric(metric_name: str) -> bool:
    """Whether a metric name produces strictly 0/1 scores per example."""
    return metric_name in {"execution_accuracy", "exact_set_match"}


def summarize_model_metric(
    results: Iterable[Result],
    *,
    model_id: str,
    metric_name: str,
    ci_level: float = 0.95,
) -> ModelMetricSummary:
    """Mean + appropriate CI for one (model, metric) slice.

    Picks Wilson score for binary metrics with n < ``SMALL_N_THRESHOLD``
    (more reliable coverage in small samples); falls back to percentile
    bootstrap otherwise. The chosen method appears on the result so the
    dashboard can label every interval.

    Empty slices raise ``ValueError`` — a CI on zero observations has no
    interpretation and silent NaNs would leak into headline tables.
    """
    scores = [
        r.metric_scores[metric_name]
        for r in results
        if r.model_id == model_id and metric_name in r.metric_scores
    ]
    if not scores:
        raise ValueError(f"no results for model_id={model_id!r}, metric_name={metric_name!r}")

    n = len(scores)
    is_binary = is_binary_metric(metric_name) and all(s in (0.0, 1.0) for s in scores)
    is_small = n < SMALL_N_THRESHOLD

    ci: CIResult
    if is_binary and is_small:
        ci = wilson_ci(round(sum(scores)), n, ci=ci_level)
    else:
        ci = bootstrap_ci(scores, ci=ci_level)

    return ModelMetricSummary(
        model_id=model_id,
        metric_name=metric_name,
        n=n,
        mean=ci.mean,
        lo=ci.lo,
        hi=ci.hi,
        method=ci.method,
        is_small_sample=is_small,
    )


def summarize_run(results: Sequence[Result]) -> list[ModelMetricSummary]:
    """All ``(model_id, metric_name)`` summaries in the run.

    Iterates each model x each metric present on at least one result.
    Sorted by (model_id, metric_name) for deterministic display.
    """
    pairs: set[tuple[str, str]] = set()
    for r in results:
        for metric_name in r.metric_scores:
            pairs.add((r.model_id, metric_name))

    out: list[ModelMetricSummary] = []
    for model_id, metric_name in sorted(pairs):
        out.append(summarize_model_metric(results, model_id=model_id, metric_name=metric_name))
    return out


class CostQualityPoint(BaseModel):
    """One point on the cost / latency / accuracy plane (per model)."""

    model_id: str
    n: int
    mean_ea: float
    mean_cost_usd: float
    mean_latency_ms: float

    model_config = ConfigDict(frozen=True)


def cost_quality_points(
    results: Sequence[Result], *, ea_metric: str = "execution_accuracy"
) -> list[CostQualityPoint]:
    """Per-model means of EA, cost, and latency for the Pareto page.

    Cost rows with ``cost_usd is None`` (missing pricing) are skipped
    from the cost mean to avoid silently treating them as $0.
    """
    by_model: dict[str, list[Result]] = {}
    for r in results:
        by_model.setdefault(r.model_id, []).append(r)

    out: list[CostQualityPoint] = []
    for model_id in sorted(by_model):
        rows = by_model[model_id]
        if not rows:
            continue
        eas = [r.metric_scores[ea_metric] for r in rows if ea_metric in r.metric_scores]
        if not eas:
            continue
        costs = [r.cost_usd for r in rows if r.cost_usd is not None]
        latencies = [r.latency_ms for r in rows]
        out.append(
            CostQualityPoint(
                model_id=model_id,
                n=len(rows),
                mean_ea=sum(eas) / len(eas),
                mean_cost_usd=sum(costs) / len(costs) if costs else 0.0,
                mean_latency_ms=sum(latencies) / len(latencies),
            )
        )
    return out


class ModelComparison(BaseModel):
    """Outcome of comparing model A vs model B on the same example set."""

    model_a: str
    model_b: str
    metric_name: str
    n_paired: int
    is_binary: bool
    mcnemar: McNemarResult | None
    paired_diff: PairedDiffResult | None
    a_only_correct_examples: list[str]
    b_only_correct_examples: list[str]

    model_config = ConfigDict(frozen=True)


def compare_models(
    results: Sequence[Result],
    *,
    model_a: str,
    model_b: str,
    metric_name: str,
) -> ModelComparison:
    """Paired comparison of two models on the same example set.

    Requires both arms to have scored the same ``example_id``s. If
    either side has examples the other doesn't, raises ``ValueError``
    — the dashboard renders an error pane rather than silently
    dropping examples (which would tilt the comparison).
    """
    a_by_id = {r.example_id: r for r in results if r.model_id == model_a}
    b_by_id = {r.example_id: r for r in results if r.model_id == model_b}

    if not a_by_id:
        raise ValueError(f"no results for model_a={model_a!r}")
    if not b_by_id:
        raise ValueError(f"no results for model_b={model_b!r}")

    if set(a_by_id) != set(b_by_id):
        only_a = set(a_by_id) - set(b_by_id)
        only_b = set(b_by_id) - set(a_by_id)
        raise ValueError(
            f"models scored different example sets; "
            f"|a_only|={len(only_a)}, |b_only|={len(only_b)}. "
            "Paired comparison requires identical example_id sets."
        )

    paired_ids = sorted(a_by_id)
    a_scores = [a_by_id[i].metric_scores[metric_name] for i in paired_ids]
    b_scores = [b_by_id[i].metric_scores[metric_name] for i in paired_ids]

    is_binary = (
        is_binary_metric(metric_name)
        and all(s in (0.0, 1.0) for s in a_scores)
        and all(s in (0.0, 1.0) for s in b_scores)
    )

    mcnemar = mcnemar_test(a_scores, b_scores) if is_binary else None
    paired_diff = paired_bootstrap_diff(a_scores, b_scores) if not is_binary else None

    a_only_correct = [
        i
        for i in paired_ids
        if (a_by_id[i].metric_scores[metric_name] > b_by_id[i].metric_scores[metric_name])
    ]
    b_only_correct = [
        i
        for i in paired_ids
        if (b_by_id[i].metric_scores[metric_name] > a_by_id[i].metric_scores[metric_name])
    ]

    return ModelComparison(
        model_a=model_a,
        model_b=model_b,
        metric_name=metric_name,
        n_paired=len(paired_ids),
        is_binary=is_binary,
        mcnemar=mcnemar,
        paired_diff=paired_diff,
        a_only_correct_examples=a_only_correct,
        b_only_correct_examples=b_only_correct,
    )


def filter_results(
    results: Sequence[Result],
    *,
    model_id: str | None = None,
    dataset_name: str | None = None,
    metric_name: str | None = None,
    correctness: str = "any",  # "any" | "correct" | "wrong"
) -> list[Result]:
    """Drill-down filter helper.

    ``correctness`` operates against ``metric_name`` if both are given;
    ignored otherwise. ``"correct"`` matches score == 1.0, ``"wrong"``
    matches score < 1.0. This mirrors the binary EA contract; for
    continuous metrics a threshold-based filter is out of scope here
    (the drill-down page should expose a slider for those instead).
    """
    out: list[Result] = []
    for r in results:
        if model_id is not None and r.model_id != model_id:
            continue
        if dataset_name is not None and r.dataset_name != dataset_name:
            continue
        if correctness != "any" and metric_name is not None:
            score = r.metric_scores.get(metric_name)
            if score is None:
                continue
            if correctness == "correct" and score < 1.0:
                continue
            if correctness == "wrong" and score >= 1.0:
                continue
        out.append(r)
    return out
