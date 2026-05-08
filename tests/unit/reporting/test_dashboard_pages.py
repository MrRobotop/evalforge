"""Smoke tests for Streamlit pages.

Streamlit pages execute their bodies at import time, which makes them
awkward to unit-test. We test that:

1. ``dashboard.main()`` runs without raising when no results JSONL is
   present (it should display a warning, not crash).
2. Each page module imports cleanly when ``EVALFORGE_RESULTS_JSONL``
   points at a real fixture file.

The Streamlit calls are not visually verified here — page tests prove
the *data wiring* is correct; visual rendering is verified by running
the dashboard manually and committing screenshots.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from evalforge.runner.result import Result


def _result(**overrides: object) -> Result:
    defaults = {
        "example_id": "e1",
        "dataset_name": "spider",
        "db_id": "x",
        "model_id": "m1",
        "prompt_version": "generation.v1",
        "question": "q",
        "gold_sql": "SELECT 1",
        "raw_response": "SELECT 1",
        "predicted_sql": "SELECT 1",
        "input_tokens": 5,
        "output_tokens": 5,
        "cost_usd": 0.0001,
        "latency_ms": 1.0,
        "cached": False,
        "metric_scores": {"execution_accuracy": 1.0},
    }
    defaults.update(overrides)
    return Result(**defaults)


@pytest.mark.fast
def test_get_results_path_uses_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evalforge.reporting.dashboard import get_results_path

    custom = str(tmp_path / "custom.jsonl")
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", custom)
    assert str(get_results_path()) == custom


@pytest.mark.fast
def test_get_results_path_default(monkeypatch: pytest.MonkeyPatch) -> None:
    from evalforge.reporting.dashboard import get_results_path

    monkeypatch.delenv("EVALFORGE_RESULTS_JSONL", raising=False)
    assert str(get_results_path()) == "results/results.jsonl"


@pytest.mark.fast
def test_dashboard_main_runs_without_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(tmp_path / "missing.jsonl"))
    from evalforge.reporting.dashboard import main

    main()  # streamlit calls are no-ops outside a server, just shouldn't raise


@pytest.mark.fast
def test_dashboard_main_runs_with_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(_result().model_dump(), default=str))
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(p))
    from evalforge.reporting.dashboard import main

    main()


def _import_page(module_name: str) -> None:
    # Streamlit pages execute their bodies on import; remove from cache
    # so each call re-runs.
    sys.modules.pop(module_name, None)
    importlib.import_module(module_name)


@pytest.mark.fast
def test_overview_page_imports_with_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "r.jsonl"
    rows = [
        _result(example_id="e1", model_id="m1", metric_scores={"execution_accuracy": 1.0}),
        _result(example_id="e2", model_id="m1", metric_scores={"execution_accuracy": 0.0}),
        _result(example_id="e1", model_id="m2", metric_scores={"execution_accuracy": 1.0}),
    ]
    p.write_text("\n".join(json.dumps(r.model_dump(), default=str) for r in rows))
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(p))
    _import_page("evalforge.reporting.pages.01_Overview")


@pytest.mark.fast
def test_overview_page_imports_without_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(tmp_path / "missing.jsonl"))
    _import_page("evalforge.reporting.pages.01_Overview")


@pytest.mark.fast
def test_cost_quality_page_imports_with_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "r.jsonl"
    rows = [
        _result(
            example_id=f"e{i}",
            model_id="m1",
            cost_usd=0.0001 * (i + 1),
            metric_scores={"execution_accuracy": float(i % 2 == 0)},
        )
        for i in range(4)
    ]
    p.write_text("\n".join(json.dumps(r.model_dump(), default=str) for r in rows))
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(p))
    _import_page("evalforge.reporting.pages.02_Cost_Quality")


@pytest.mark.fast
def test_cost_quality_page_imports_without_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(tmp_path / "missing.jsonl"))
    _import_page("evalforge.reporting.pages.02_Cost_Quality")


def _two_model_jsonl(path: Path) -> None:
    rows = []
    for i in range(4):
        rows.append(
            _result(
                example_id=f"e{i}",
                model_id="m1",
                metric_scores={
                    "execution_accuracy": float(i % 2 == 0),
                    "component_match": 0.5 + 0.05 * i,
                },
            )
        )
        rows.append(
            _result(
                example_id=f"e{i}",
                model_id="m2",
                metric_scores={
                    "execution_accuracy": float(i % 3 == 0),
                    "component_match": 0.4 + 0.05 * i,
                },
            )
        )
    path.write_text("\n".join(json.dumps(r.model_dump(), default=str) for r in rows))


@pytest.mark.fast
def test_compare_models_page_imports_with_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "r.jsonl"
    _two_model_jsonl(p)
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(p))
    _import_page("evalforge.reporting.pages.03_Compare_Models")


@pytest.mark.fast
def test_compare_models_page_imports_without_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(tmp_path / "missing.jsonl"))
    _import_page("evalforge.reporting.pages.03_Compare_Models")


@pytest.mark.fast
def test_compare_models_page_with_only_one_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Single-model JSONL — page should render a warning, not crash.
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(_result().model_dump(), default=str))
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(p))
    _import_page("evalforge.reporting.pages.03_Compare_Models")


@pytest.mark.fast
def test_drill_down_page_imports_with_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "r.jsonl"
    _two_model_jsonl(p)
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(p))
    _import_page("evalforge.reporting.pages.04_Drill_Down")


@pytest.mark.fast
def test_drill_down_page_imports_without_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(tmp_path / "missing.jsonl"))
    _import_page("evalforge.reporting.pages.04_Drill_Down")


@pytest.mark.fast
def test_judge_calibration_page_imports_without_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_CALIBRATION_JSONL", str(tmp_path / "missing.jsonl"))
    _import_page("evalforge.reporting.pages.05_Judge_Calibration")


@pytest.mark.fast
def test_judge_calibration_page_imports_with_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "cal.jsonl"
    rows = [
        {
            "human_label": True,
            "judge_verdicts": [
                {"judge_id": "gpt-4o-mini+rubric.v1", "correct": True},
            ],
        },
        {
            "human_label": False,
            "judge_verdicts": [
                {"judge_id": "gpt-4o-mini+rubric.v1", "correct": False},
            ],
        },
        {
            "human_label": True,
            "judge_verdicts": [
                {"judge_id": "gpt-4o-mini+rubric.v1", "correct": False},
            ],
        },
        {
            "human_label": False,
            "judge_verdicts": [
                {"judge_id": "gpt-4o-mini+rubric.v1", "correct": True},
            ],
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setenv("EVALFORGE_CALIBRATION_JSONL", str(p))
    _import_page("evalforge.reporting.pages.05_Judge_Calibration")


@pytest.mark.fast
def test_regression_tracker_page_without_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "candidate.jsonl"
    p.write_text(json.dumps(_result().model_dump(), default=str))
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(p))
    monkeypatch.setenv("EVALFORGE_BASELINE_RESULTS_JSONL", str(tmp_path / "no_baseline.jsonl"))
    _import_page("evalforge.reporting.pages.06_Regression_Tracker")


@pytest.mark.fast
def test_regression_tracker_page_with_both_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "baseline.jsonl"
    cand = tmp_path / "candidate.jsonl"
    base_rows = [
        _result(example_id=f"e{i}", model_id="m1", metric_scores={"execution_accuracy": 1.0})
        for i in range(3)
    ]
    cand_rows = [
        _result(
            example_id=f"e{i}", model_id="m1", metric_scores={"execution_accuracy": float(i != 1)}
        )
        for i in range(3)
    ]
    base.write_text("\n".join(json.dumps(r.model_dump(), default=str) for r in base_rows))
    cand.write_text("\n".join(json.dumps(r.model_dump(), default=str) for r in cand_rows))
    monkeypatch.setenv("EVALFORGE_RESULTS_JSONL", str(cand))
    monkeypatch.setenv("EVALFORGE_BASELINE_RESULTS_JSONL", str(base))
    _import_page("evalforge.reporting.pages.06_Regression_Tracker")
