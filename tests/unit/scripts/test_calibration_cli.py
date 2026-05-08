"""Unit tests for the calibration scripts (pure helpers + CLI smoke)."""

from __future__ import annotations

import math

import pytest
from click.testing import CliRunner


@pytest.mark.fast
def test_build_calibration_help_runs() -> None:
    from scripts.build_calibration_set import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--out" in result.output
    assert "--n" in result.output


@pytest.mark.fast
def test_run_calibration_help_runs() -> None:
    from scripts.run_judge_calibration import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--judge-spec" in result.output


@pytest.mark.fast
def test_perturb_flip_first_gt() -> None:
    from scripts.build_calibration_set import perturb

    out = perturb("SELECT name FROM users WHERE age > 30", "flip_first_gt")
    assert ">" not in out.split("WHERE", 1)[1]


@pytest.mark.fast
def test_perturb_add_always_false() -> None:
    from scripts.build_calibration_set import perturb

    out = perturb("SELECT 1", "add_always_false")
    assert out.endswith("AND 1=0")


@pytest.mark.fast
def test_perturb_count_star_to_count_one() -> None:
    from scripts.build_calibration_set import perturb

    out = perturb("SELECT count(*) FROM users", "count_star_to_count_one")
    assert "count(1)" in out
    assert "count(*)" not in out


@pytest.mark.fast
def test_perturb_drop_first_select_column() -> None:
    from scripts.build_calibration_set import perturb

    out = perturb("SELECT id, name FROM users", "drop_first_select_column")
    assert "id" not in out.split("FROM", 1)[0]


@pytest.mark.fast
def test_perturb_unknown_strategy_raises() -> None:
    from scripts.build_calibration_set import perturb

    with pytest.raises(ValueError, match="unknown strategy"):
        perturb("SELECT 1", "no_such_strategy")


@pytest.mark.fast
def test_build_items_alternates_gold_and_perturbed() -> None:
    from scripts.build_calibration_set import build_items

    examples = [
        {
            "id": f"spider_x_{i:04d}",
            "db_id": "x",
            "question": f"q{i}",
            "gold_sql": f"SELECT count(*) FROM t WHERE i > {i}",  # noqa: S608
        }
        for i in range(10)
    ]
    items = build_items(examples, n=4, seed=0)
    assert len(items) == 4
    # Even indices: gold-as-predicted (perturbation == "none")
    assert items[0]["perturbation"] == "none"
    assert items[2]["perturbation"] == "none"
    # Odd indices: actual perturbations applied
    assert items[1]["perturbation"] != "none"
    assert items[3]["perturbation"] != "none"


@pytest.mark.fast
def test_parse_judge_spec_simple() -> None:
    from scripts.run_judge_calibration import parse_judge_spec

    assert parse_judge_spec("gpt-4o-mini:rubric.v1") == ("gpt-4o-mini", "rubric.v1")


@pytest.mark.fast
def test_parse_judge_spec_with_colons_in_model_id() -> None:
    from scripts.run_judge_calibration import parse_judge_spec

    # ollama/qwen2.5-coder:32b has a colon in the model_id; only the
    # last colon separates model_id from prompt_version.
    assert parse_judge_spec("ollama/qwen2.5-coder:32b:rubric.v1") == (
        "ollama/qwen2.5-coder:32b",
        "rubric.v1",
    )


@pytest.mark.fast
def test_parse_judge_spec_no_colon_raises() -> None:
    from scripts.run_judge_calibration import parse_judge_spec

    with pytest.raises(ValueError, match="model_id:prompt_version"):
        parse_judge_spec("just-a-model-id")


@pytest.mark.fast
def test_load_labeled_reads_jsonl(tmp_path) -> None:
    import json

    from scripts.run_judge_calibration import load_labeled

    p = tmp_path / "labels.jsonl"
    p.write_text(
        json.dumps({"id": "a", "human_label": True})
        + "\n"
        + json.dumps({"id": "b", "human_label": False})
        + "\n"
    )
    rows = load_labeled(p)
    assert len(rows) == 2
    assert rows[0]["id"] == "a"


@pytest.mark.fast
def test_render_report_markdown_includes_each_judge_id() -> None:
    from scripts.run_judge_calibration import render_report_markdown

    summaries = [
        {
            "judge_id": "j1",
            "n_total": 50,
            "n_paired": 48,
            "n_abstained": 2,
            "kappa": 0.72,
            "percent_agreement": 0.86,
            "false_positive_rate": 0.10,
            "false_negative_rate": 0.18,
        },
        {
            "judge_id": "j2",
            "n_total": 50,
            "n_paired": 50,
            "n_abstained": 0,
            "kappa": 0.65,
            "percent_agreement": 0.82,
            "false_positive_rate": 0.20,
            "false_negative_rate": 0.16,
        },
    ]
    out = render_report_markdown(summaries)
    assert "j1" in out
    assert "j2" in out
    assert "0.720" in out  # kappa rendered to 3 decimals
    # Best config is the higher-kappa one.
    assert "Best config" in out.splitlines()[-1]
    assert "j1" in out.splitlines()[-1]


@pytest.mark.fast
def test_render_report_when_all_kappas_nan() -> None:
    from scripts.run_judge_calibration import render_report_markdown

    summaries = [
        {
            "judge_id": "j1",
            "n_total": 0,
            "n_paired": 0,
            "n_abstained": 0,
            "kappa": math.nan,
            "percent_agreement": math.nan,
            "false_positive_rate": math.nan,
            "false_negative_rate": math.nan,
        }
    ]
    out = render_report_markdown(summaries)
    assert "all kappas were NaN" in out
