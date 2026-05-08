"""Tests for the dashboard data layer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalforge.reporting.data import (
    SMALL_N_THRESHOLD,
    CostQualityPoint,
    ModelComparison,
    ModelMetricSummary,
    compare_models,
    cost_quality_points,
    filter_results,
    is_binary_metric,
    load_results_jsonl,
    summarize_model_metric,
    summarize_run,
)
from evalforge.runner.result import Result


def _result(
    *,
    example_id: str = "e1",
    model_id: str = "m1",
    metric_scores: dict[str, float] | None = None,
    cost_usd: float | None = 0.0001,
    latency_ms: float = 1.0,
    dataset_name: str = "spider",
    db_id: str = "x",
) -> Result:
    return Result(
        example_id=example_id,
        dataset_name=dataset_name,
        db_id=db_id,
        model_id=model_id,
        prompt_version="generation.v1",
        question="q",
        gold_sql="SELECT 1",
        raw_response="SELECT 1",
        predicted_sql="SELECT 1",
        input_tokens=5,
        output_tokens=5,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        cached=False,
        metric_scores=metric_scores or {"execution_accuracy": 1.0},
    )


# ---------- load_results_jsonl ----------


@pytest.mark.fast
def test_load_results_jsonl_round_trips(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    rows = [_result(example_id="e1"), _result(example_id="e2")]
    p.write_text("\n".join(json.dumps(r.model_dump(), default=str) for r in rows))
    loaded = load_results_jsonl(p)
    assert len(loaded) == 2
    assert {r.example_id for r in loaded} == {"e1", "e2"}


@pytest.mark.fast
def test_load_results_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    p = tmp_path / "r.jsonl"
    rows = [_result(example_id="e1"), _result(example_id="e2")]
    body = "\n".join(
        [
            "",
            json.dumps(rows[0].model_dump(), default=str),
            "",
            "",
            json.dumps(rows[1].model_dump(), default=str),
            "",
        ]
    )
    p.write_text(body)
    assert len(load_results_jsonl(p)) == 2


@pytest.mark.fast
def test_load_results_jsonl_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="results JSONL not found"):
        load_results_jsonl(tmp_path / "no.jsonl")


# ---------- summarize_model_metric ----------


@pytest.mark.fast
def test_summarize_picks_wilson_for_small_binary() -> None:
    rows = [
        _result(example_id=f"e{i}", metric_scores={"execution_accuracy": float(i % 2 == 0)})
        for i in range(10)  # n=10 < SMALL_N_THRESHOLD
    ]
    s = summarize_model_metric(rows, model_id="m1", metric_name="execution_accuracy")
    assert isinstance(s, ModelMetricSummary)
    assert s.method == "wilson_score"
    assert s.is_small_sample is True
    assert s.n == 10


@pytest.mark.fast
def test_summarize_picks_bootstrap_for_large_binary() -> None:
    rows = [
        _result(example_id=f"e{i}", metric_scores={"execution_accuracy": float(i % 2 == 0)})
        for i in range(50)  # n=50 ≥ SMALL_N_THRESHOLD
    ]
    s = summarize_model_metric(rows, model_id="m1", metric_name="execution_accuracy")
    assert s.method == "percentile_bootstrap"
    assert s.is_small_sample is False
    assert s.n == 50


@pytest.mark.fast
def test_summarize_picks_bootstrap_for_continuous() -> None:
    # Component match returns floats in [0,1]; bootstrap regardless of n.
    rows = [
        _result(example_id=f"e{i}", metric_scores={"component_match": 0.5 + i * 0.01})
        for i in range(10)
    ]
    s = summarize_model_metric(rows, model_id="m1", metric_name="component_match")
    assert s.method == "percentile_bootstrap"


@pytest.mark.fast
def test_summarize_empty_slice_raises() -> None:
    with pytest.raises(ValueError, match="no results"):
        summarize_model_metric([], model_id="m1", metric_name="execution_accuracy")


@pytest.mark.fast
def test_summarize_filters_to_named_model_only() -> None:
    rows = [
        _result(example_id="e1", model_id="m1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e2", model_id="m2", metric_scores={"execution_accuracy": 0.0}),
    ]
    s = summarize_model_metric(rows, model_id="m1", metric_name="execution_accuracy")
    assert s.n == 1
    assert s.mean == 1.0


# ---------- summarize_run ----------


@pytest.mark.fast
def test_summarize_run_iterates_all_model_metric_pairs() -> None:
    rows = [
        _result(
            example_id="e1",
            model_id="m1",
            metric_scores={"execution_accuracy": 1.0, "exact_set_match": 1.0},
        ),
        _result(
            example_id="e2",
            model_id="m2",
            metric_scores={"execution_accuracy": 0.0, "exact_set_match": 0.0},
        ),
    ]
    summaries = summarize_run(rows)
    pairs = {(s.model_id, s.metric_name) for s in summaries}
    assert pairs == {
        ("m1", "execution_accuracy"),
        ("m1", "exact_set_match"),
        ("m2", "execution_accuracy"),
        ("m2", "exact_set_match"),
    }


@pytest.mark.fast
def test_summarize_run_sorted_deterministically() -> None:
    rows = [
        _result(example_id="e1", model_id="m_z", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e2", model_id="m_a", metric_scores={"execution_accuracy": 0.5}),
    ]
    summaries = summarize_run(rows)
    keys = [(s.model_id, s.metric_name) for s in summaries]
    assert keys == sorted(keys)


@pytest.mark.fast
def test_summarize_run_empty_results_returns_empty_list() -> None:
    assert summarize_run([]) == []


# ---------- cost_quality_points ----------


@pytest.mark.fast
def test_cost_quality_points_one_per_model() -> None:
    rows = [
        _result(
            example_id="e1",
            model_id="m1",
            metric_scores={"execution_accuracy": 1.0},
            cost_usd=0.0001,
            latency_ms=10.0,
        ),
        _result(
            example_id="e2",
            model_id="m1",
            metric_scores={"execution_accuracy": 0.0},
            cost_usd=0.0002,
            latency_ms=20.0,
        ),
        _result(
            example_id="e1",
            model_id="m2",
            metric_scores={"execution_accuracy": 1.0},
            cost_usd=0.001,
            latency_ms=5.0,
        ),
    ]
    points = cost_quality_points(rows)
    assert len(points) == 2
    by_model = {p.model_id: p for p in points}
    assert by_model["m1"].mean_ea == 0.5
    assert by_model["m1"].mean_cost_usd == pytest.approx(0.00015)
    assert by_model["m1"].mean_latency_ms == pytest.approx(15.0)
    assert by_model["m2"].n == 1


@pytest.mark.fast
def test_cost_quality_points_skips_none_cost_in_mean() -> None:
    # If half the rows are missing pricing, the cost mean is over the rest only.
    rows = [
        _result(
            example_id="e1",
            model_id="m1",
            cost_usd=0.001,
            metric_scores={"execution_accuracy": 1.0},
        ),
        _result(
            example_id="e2", model_id="m1", cost_usd=None, metric_scores={"execution_accuracy": 1.0}
        ),
    ]
    [point] = cost_quality_points(rows)
    assert point.mean_cost_usd == pytest.approx(0.001)
    assert point.n == 2  # n still counts both


@pytest.mark.fast
def test_cost_quality_points_all_none_costs_yields_zero_mean() -> None:
    rows = [
        _result(
            example_id=f"e{i}",
            model_id="m1",
            cost_usd=None,
            metric_scores={"execution_accuracy": 1.0},
        )
        for i in range(3)
    ]
    [point] = cost_quality_points(rows)
    assert point.mean_cost_usd == 0.0


# ---------- compare_models ----------


@pytest.mark.fast
def test_compare_models_paired_binary_uses_mcnemar() -> None:
    rows = []
    for i in range(10):
        rows.append(
            _result(
                example_id=f"e{i}",
                model_id="m1",
                metric_scores={"execution_accuracy": float(i % 2 == 0)},
            )
        )
        rows.append(
            _result(
                example_id=f"e{i}",
                model_id="m2",
                metric_scores={"execution_accuracy": float(i % 3 == 0)},
            )
        )
    cmp = compare_models(rows, model_a="m1", model_b="m2", metric_name="execution_accuracy")
    assert isinstance(cmp, ModelComparison)
    assert cmp.is_binary is True
    assert cmp.mcnemar is not None
    assert cmp.paired_diff is None
    assert cmp.n_paired == 10


@pytest.mark.fast
def test_compare_models_continuous_uses_paired_bootstrap() -> None:
    rows = []
    for i in range(10):
        rows.append(
            _result(
                example_id=f"e{i}", model_id="m1", metric_scores={"component_match": 0.5 + i * 0.01}
            )
        )
        rows.append(
            _result(
                example_id=f"e{i}", model_id="m2", metric_scores={"component_match": 0.4 + i * 0.01}
            )
        )
    cmp = compare_models(rows, model_a="m1", model_b="m2", metric_name="component_match")
    assert cmp.is_binary is False
    assert cmp.mcnemar is None
    assert cmp.paired_diff is not None
    assert cmp.paired_diff.mean_diff == pytest.approx(0.1)


@pytest.mark.fast
def test_compare_models_disjoint_examples_raises() -> None:
    rows = [
        _result(example_id="e1", model_id="m1"),
        _result(example_id="e2", model_id="m2"),  # different example
    ]
    with pytest.raises(ValueError, match="different example sets"):
        compare_models(rows, model_a="m1", model_b="m2", metric_name="execution_accuracy")


@pytest.mark.fast
def test_compare_models_missing_arm_raises() -> None:
    rows = [_result(example_id="e1", model_id="m1")]
    with pytest.raises(ValueError, match="no results for model_b"):
        compare_models(rows, model_a="m1", model_b="m2", metric_name="execution_accuracy")


@pytest.mark.fast
def test_compare_models_collects_disagreement_examples() -> None:
    rows = [
        _result(example_id="e1", model_id="m1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e1", model_id="m2", metric_scores={"execution_accuracy": 0.0}),
        _result(example_id="e2", model_id="m1", metric_scores={"execution_accuracy": 0.0}),
        _result(example_id="e2", model_id="m2", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e3", model_id="m1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e3", model_id="m2", metric_scores={"execution_accuracy": 1.0}),
    ]
    cmp = compare_models(rows, model_a="m1", model_b="m2", metric_name="execution_accuracy")
    assert cmp.a_only_correct_examples == ["e1"]
    assert cmp.b_only_correct_examples == ["e2"]


# ---------- filter_results ----------


@pytest.mark.fast
def test_filter_by_model() -> None:
    rows = [_result(example_id="e1", model_id="m1"), _result(example_id="e2", model_id="m2")]
    out = filter_results(rows, model_id="m1")
    assert [r.example_id for r in out] == ["e1"]


@pytest.mark.fast
def test_filter_by_dataset() -> None:
    rows = [
        _result(example_id="e1", dataset_name="spider"),
        _result(example_id="e2", dataset_name="bird"),
    ]
    assert len(filter_results(rows, dataset_name="bird")) == 1


@pytest.mark.fast
def test_filter_correctness_correct_only() -> None:
    rows = [
        _result(example_id="e1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e2", metric_scores={"execution_accuracy": 0.0}),
        _result(example_id="e3", metric_scores={"execution_accuracy": 1.0}),
    ]
    out = filter_results(rows, metric_name="execution_accuracy", correctness="correct")
    assert {r.example_id for r in out} == {"e1", "e3"}


@pytest.mark.fast
def test_filter_correctness_wrong_only() -> None:
    rows = [
        _result(example_id="e1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e2", metric_scores={"execution_accuracy": 0.0}),
    ]
    out = filter_results(rows, metric_name="execution_accuracy", correctness="wrong")
    assert {r.example_id for r in out} == {"e2"}


@pytest.mark.fast
def test_filter_correctness_skips_results_missing_metric() -> None:
    rows = [
        _result(example_id="e1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e2", metric_scores={"exact_set_match": 1.0}),  # no EA
    ]
    out = filter_results(rows, metric_name="execution_accuracy", correctness="correct")
    assert [r.example_id for r in out] == ["e1"]


@pytest.mark.fast
def test_filter_combined() -> None:
    rows = [
        _result(example_id="e1", model_id="m1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e2", model_id="m1", metric_scores={"execution_accuracy": 0.0}),
        _result(example_id="e3", model_id="m2", metric_scores={"execution_accuracy": 1.0}),
    ]
    out = filter_results(
        rows, model_id="m1", metric_name="execution_accuracy", correctness="correct"
    )
    assert {r.example_id for r in out} == {"e1"}


@pytest.mark.fast
def test_is_binary_metric_known_names() -> None:
    assert is_binary_metric("execution_accuracy")
    assert is_binary_metric("exact_set_match")
    assert not is_binary_metric("component_match")
    assert not is_binary_metric("totally_made_up")


@pytest.mark.fast
def test_small_n_threshold_is_thirty() -> None:
    # Lock the threshold value; changing it would shift method choice
    # silently across the dashboard.
    assert SMALL_N_THRESHOLD == 30


@pytest.mark.fast
def test_cost_quality_point_is_frozen() -> None:
    from pydantic import ValidationError

    p = CostQualityPoint(model_id="m", n=1, mean_ea=0.5, mean_cost_usd=0.0, mean_latency_ms=1.0)
    with pytest.raises(ValidationError):
        p.mean_ea = 1.0  # type: ignore[misc]


# ---------- regression_diff ----------


@pytest.mark.fast
def test_regression_diff_per_model_means() -> None:
    from evalforge.reporting.data import regression_diff

    baseline = [
        _result(example_id=f"e{i}", model_id="m1", metric_scores={"execution_accuracy": 1.0})
        for i in range(4)
    ]
    candidate = [
        _result(
            example_id=f"e{i}",
            model_id="m1",
            metric_scores={"execution_accuracy": float(i % 2 == 0)},
        )
        for i in range(4)
    ]
    [d] = regression_diff(baseline=baseline, candidate=candidate)
    assert d.model_id == "m1"
    assert d.baseline_mean == 1.0
    assert d.candidate_mean == 0.5
    assert d.delta == pytest.approx(-0.5)
    # Half the examples regressed (e1, e3 went 1->0); none newly passed.
    assert set(d.newly_failed_examples) == {"e1", "e3"}
    assert d.newly_passed_examples == []


@pytest.mark.fast
def test_regression_diff_skips_models_only_in_one_run() -> None:
    from evalforge.reporting.data import regression_diff

    baseline = [_result(example_id="e1", model_id="m1")]
    candidate = [_result(example_id="e1", model_id="m2")]
    assert regression_diff(baseline=baseline, candidate=candidate) == []


@pytest.mark.fast
def test_regression_diff_continuous_metric_no_pass_fail_lists() -> None:
    from evalforge.reporting.data import regression_diff

    baseline = [
        _result(example_id=f"e{i}", model_id="m1", metric_scores={"component_match": 0.5})
        for i in range(3)
    ]
    candidate = [
        _result(example_id=f"e{i}", model_id="m1", metric_scores={"component_match": 0.4})
        for i in range(3)
    ]
    [d] = regression_diff(baseline=baseline, candidate=candidate, metric_name="component_match")
    assert d.delta == pytest.approx(-0.1)
    assert d.newly_failed_examples == []  # not binary; pass/fail undefined
    assert d.newly_passed_examples == []


@pytest.mark.fast
def test_regression_diff_finds_newly_passed() -> None:
    from evalforge.reporting.data import regression_diff

    baseline = [
        _result(example_id=f"e{i}", model_id="m1", metric_scores={"execution_accuracy": 0.0})
        for i in range(3)
    ]
    candidate = [
        _result(example_id=f"e{i}", model_id="m1", metric_scores={"execution_accuracy": 1.0})
        for i in range(3)
    ]
    [d] = regression_diff(baseline=baseline, candidate=candidate)
    assert d.newly_failed_examples == []
    assert set(d.newly_passed_examples) == {"e0", "e1", "e2"}


# ---------- judge_agreement_matrix ----------


@pytest.mark.fast
def test_judge_agreement_matrix_one_judge_perfect() -> None:
    from evalforge.reporting.data import judge_agreement_matrix

    rows = [
        {
            "human_label": True,
            "judge_verdicts": [{"judge_id": "j1", "correct": True}],
        },
        {
            "human_label": False,
            "judge_verdicts": [{"judge_id": "j1", "correct": False}],
        },
        {
            "human_label": True,
            "judge_verdicts": [{"judge_id": "j1", "correct": True}],
        },
        {
            "human_label": False,
            "judge_verdicts": [{"judge_id": "j1", "correct": False}],
        },
    ]
    judges, matrix = judge_agreement_matrix(rows)
    assert judges == ["j1"]
    assert matrix[0][0] == pytest.approx(1.0)


@pytest.mark.fast
def test_judge_agreement_matrix_drops_abstentions() -> None:
    from evalforge.reporting.data import judge_agreement_matrix

    rows = [
        {
            "human_label": True,
            "judge_verdicts": [
                {"judge_id": "j1", "correct": True},
                {"judge_id": "j2", "correct": None},  # abstain
            ],
        },
        {
            "human_label": False,
            "judge_verdicts": [
                {"judge_id": "j1", "correct": False},
                {"judge_id": "j2", "correct": False},
            ],
        },
    ]
    judges, matrix = judge_agreement_matrix(rows)
    assert set(judges) == {"j1", "j2"}
    by_id = dict(zip(judges, matrix, strict=True))
    # j1 has 2 paired (perfect agreement) → kappa = 1
    assert by_id["j1"][0] == pytest.approx(1.0)
    # j2 has only 1 paired (after abstention drop) → kappa = NaN-ish (constant)
    import math

    assert math.isnan(by_id["j2"][0])


@pytest.mark.fast
def test_judge_agreement_matrix_empty_rows() -> None:
    from evalforge.reporting.data import judge_agreement_matrix

    judges, matrix = judge_agreement_matrix([])
    assert judges == []
    assert matrix == []
