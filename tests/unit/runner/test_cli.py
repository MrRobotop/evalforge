"""Smoke tests for the evalforge CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from evalforge.cli import cli


@pytest.mark.fast
def test_cli_help_runs() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output


@pytest.mark.fast
def test_run_help_runs() -> None:
    result = CliRunner().invoke(cli, ["run", "--help"])
    assert result.exit_code == 0
    assert "--config" in result.output
    assert "--limit" in result.output
    assert "--results-out" in result.output


@pytest.mark.fast
def test_run_missing_config_file_errors() -> None:
    result = CliRunner().invoke(cli, ["run", "--config", "/nonexistent/x.yaml"])
    # click rejects missing path before our code runs.
    assert result.exit_code != 0


@pytest.mark.fast
def test_run_invalid_config_yaml_errors(tmp_path: Path) -> None:
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("not_a_dict: but missing required fields")
    result = CliRunner().invoke(cli, ["run", "--config", str(cfg)])
    assert result.exit_code != 0


@pytest.mark.fast
def test_run_end_to_end_against_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI smoke test: run the orchestrator end-to-end with a MockAdapter,
    a synthetic dataset of one example, and MLflow disabled. Verifies
    exit code, JSONL artifact shape, and stdout summary."""
    from evalforge.runner.mock import MockAdapter
    from evalforge.runner.orchestrator import _UniformExample

    fixture_db = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "smoke",
                "dataset": "spider",
                "models": ["mock"],
                "metrics": ["execution_accuracy"],
                "mlflow": {"enabled": False},
            }
        )
    )

    # Patch the orchestrator's example loader and adapter factory so the
    # run is fully self-contained against tiny.sqlite.
    examples = [
        _UniformExample(
            id="e1",
            dataset_name="spider",
            db_id="tiny",
            question="how many users?",
            gold_sql="SELECT count(*) FROM users",
            db_path=fixture_db,
        )
    ]
    import evalforge.runner.orchestrator as orch_mod

    monkeypatch.setattr(orch_mod, "load_examples", lambda _cfg: examples)
    monkeypatch.setattr(
        orch_mod,
        "_default_adapter_factory",
        lambda _mid: MockAdapter(text="SELECT count(*) FROM users"),
    )

    out_path = tmp_path / "results.jsonl"
    result = CliRunner().invoke(
        cli, ["run", "--config", str(cfg_path), "--results-out", str(out_path)]
    )
    assert result.exit_code == 0, result.output
    assert out_path.exists()

    rows = [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["example_id"] == "e1"
    assert rows[0]["metric_scores"]["execution_accuracy"] == 1.0
    assert "mlflow disabled" in result.output


@pytest.mark.fast
def test_run_limit_overrides_sample_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from evalforge.runner.mock import MockAdapter
    from evalforge.runner.orchestrator import _UniformExample

    fixture_db = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "smoke-limit",
                "dataset": "spider",
                "models": ["mock"],
                "metrics": ["execution_accuracy"],
                "sample_size": 10,
                "mlflow": {"enabled": False},
            }
        )
    )

    # 5 examples available, --limit 2 keeps only 2 in the run.
    examples = [
        _UniformExample(
            id=f"e{i}",
            dataset_name="spider",
            db_id="tiny",
            question=f"q{i}",
            gold_sql="SELECT count(*) FROM users",
            db_path=fixture_db,
        )
        for i in range(5)
    ]
    import evalforge.runner.orchestrator as orch_mod

    monkeypatch.setattr(orch_mod, "load_examples", lambda _cfg: examples)
    monkeypatch.setattr(
        orch_mod,
        "_default_adapter_factory",
        lambda _mid: MockAdapter(text="SELECT count(*) FROM users"),
    )

    out_path = tmp_path / "r.jsonl"
    result = CliRunner().invoke(
        cli,
        ["run", "--config", str(cfg_path), "--limit", "2", "--results-out", str(out_path)],
    )
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()]
    assert len(rows) == 2  # --limit overrode sample_size=10


@pytest.mark.fast
def test_baseline_config_validates() -> None:
    """The shipped baseline config must always be a valid RunConfig."""
    from evalforge.runner.config import load_run_config

    repo_root = Path(__file__).resolve().parents[3]
    cfg = load_run_config(repo_root / "configs" / "experiments" / "baseline.yaml")
    assert cfg.name == "baseline"
    assert cfg.dataset == "spider"
    assert cfg.sample_size == 100
    assert "execution_accuracy" in cfg.metrics


@pytest.mark.fast
def test_run_help_advertises_max_cost_usd() -> None:
    """The guardrail flag should be discoverable via --help."""
    result = CliRunner().invoke(cli, ["run", "--help"])
    assert result.exit_code == 0
    assert "--max-cost-usd" in result.output


def _write_results_jsonl(path: Path, results: list[object]) -> None:
    """Write a list of pydantic Results to a JSONL file (helper for the
    CLI tests that need on-disk artifacts)."""
    from evalforge.runner.tracking import write_results_jsonl

    write_results_jsonl(results, path)


def _make_result(*, model_id: str, example_id: str, score: float) -> object:
    from evalforge.runner.result import Result

    return Result(
        example_id=example_id,
        dataset_name="spider",
        db_id="x",
        model_id=model_id,
        prompt_version="v0",
        question="",
        gold_sql="",
        raw_response="",
        predicted_sql="",
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
        latency_ms=0.0,
        cached=False,
        metric_scores={"execution_accuracy": score},
    )


@pytest.mark.fast
def test_regression_gate_exits_zero_on_unchanged(tmp_path: Path) -> None:
    base = [
        _make_result(model_id="m", example_id=f"e{i}", score=1.0 if i < 80 else 0.0)
        for i in range(100)
    ]
    cand = [
        _make_result(model_id="m", example_id=f"e{i}", score=1.0 if i < 80 else 0.0)
        for i in range(100)
    ]
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    _write_results_jsonl(base_path, base)
    _write_results_jsonl(cand_path, cand)

    out = tmp_path / "comment.md"
    result = CliRunner().invoke(
        cli,
        [
            "regression-gate",
            "--baseline",
            str(base_path),
            "--candidate",
            str(cand_path),
            "--baseline-label",
            "main",
            "--candidate-label",
            "pr",
            "--comment-out",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "unchanged" in result.output
    assert out.exists()
    body = out.read_text()
    assert "<!-- evalforge-pr-comment -->" in body


@pytest.mark.fast
def test_regression_gate_exits_one_on_regression(tmp_path: Path) -> None:
    base = [
        _make_result(model_id="m", example_id=f"e{i}", score=1.0 if i < 95 else 0.0)
        for i in range(100)
    ]
    cand = [
        _make_result(model_id="m", example_id=f"e{i}", score=1.0 if i < 75 else 0.0)
        for i in range(100)
    ]
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    _write_results_jsonl(base_path, base)
    _write_results_jsonl(cand_path, cand)

    result = CliRunner().invoke(
        cli,
        [
            "regression-gate",
            "--baseline",
            str(base_path),
            "--candidate",
            str(cand_path),
        ],
    )
    assert result.exit_code == 1, result.output
    assert "regressed" in result.output


@pytest.mark.fast
def test_post_pr_comment_dry_run_prints_body(tmp_path: Path) -> None:
    body = tmp_path / "c.md"
    body.write_text("hello world", encoding="utf-8")
    result = CliRunner().invoke(
        cli,
        [
            "post-pr-comment",
            "--body-file",
            str(body),
            "--repo",
            "x/y",
            "--pr",
            "1",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "hello world" in result.output


@pytest.mark.fast
def test_post_pr_comment_dry_run_via_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EVALFORGE_PR_COMMENT_DRY_RUN=1 should also short-circuit -- handy
    for CI debugging without changing the workflow yaml."""
    body = tmp_path / "c.md"
    body.write_text("env-var path", encoding="utf-8")
    monkeypatch.setenv("EVALFORGE_PR_COMMENT_DRY_RUN", "1")
    result = CliRunner().invoke(
        cli,
        [
            "post-pr-comment",
            "--body-file",
            str(body),
            "--repo",
            "x/y",
            "--pr",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "env-var path" in result.output


@pytest.mark.fast
def test_update_baseline_promotes_when_source_has_rows(tmp_path: Path) -> None:
    src = tmp_path / "src.jsonl"
    dst = tmp_path / "baselines" / "main.jsonl"
    _write_results_jsonl(src, [_make_result(model_id="m", example_id="e1", score=1.0)])
    result = CliRunner().invoke(cli, ["update-baseline", "--from", str(src), "--to", str(dst)])
    assert result.exit_code == 0, result.output
    assert dst.exists()
    assert dst.read_text() == src.read_text()


@pytest.mark.fast
def test_update_baseline_refuses_empty_source(tmp_path: Path) -> None:
    src = tmp_path / "empty.jsonl"
    src.write_text("", encoding="utf-8")
    dst = tmp_path / "out.jsonl"
    result = CliRunner().invoke(cli, ["update-baseline", "--from", str(src), "--to", str(dst)])
    assert result.exit_code == 2, result.output
    assert not dst.exists()


@pytest.mark.fast
def test_run_max_cost_usd_aborts_on_budget_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end CLI test: --max-cost-usd should fail closed when the
    running cost crosses the limit. We force costs above the budget by
    making the MockAdapter charge per call."""
    from evalforge.runner.mock import MockAdapter
    from evalforge.runner.orchestrator import _UniformExample

    fixture_db = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"

    class _PaidMock(MockAdapter):
        async def complete(self, prompt, **kwargs):  # type: ignore[override]
            r = await super().complete(prompt, **kwargs)
            return r.model_copy(update={"cost_usd": 1.00})

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "guardrail-smoke",
                "dataset": "spider",
                "models": ["paid-mock"],
                "metrics": ["execution_accuracy"],
                "mlflow": {"enabled": False},
            }
        )
    )

    examples = [
        _UniformExample(
            id=f"e{i}",
            dataset_name="spider",
            db_id="tiny",
            question=f"q{i}",
            gold_sql="SELECT count(*) FROM users",
            db_path=fixture_db,
        )
        for i in range(5)
    ]
    import evalforge.runner.orchestrator as orch_mod

    monkeypatch.setattr(orch_mod, "load_examples", lambda _cfg: examples)
    monkeypatch.setattr(
        orch_mod,
        "_default_adapter_factory",
        lambda _mid: _PaidMock(text="SELECT count(*) FROM users"),
    )

    out = tmp_path / "r.jsonl"
    # 5 examples * $1 each = $5 cumulative; the guardrail trips at >$2.
    result = CliRunner().invoke(
        cli,
        [
            "run",
            "--config",
            str(cfg_path),
            "--results-out",
            str(out),
            "--max-cost-usd",
            "2.0",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "cost budget exceeded" in result.output.lower()


@pytest.mark.fast
def test_run_max_cost_usd_zero_disables_guardrail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--max-cost-usd 0 means no limit; the run should complete cleanly
    even when costs are arbitrarily high."""
    from evalforge.runner.mock import MockAdapter
    from evalforge.runner.orchestrator import _UniformExample

    fixture_db = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "name": "no-guardrail",
                "dataset": "spider",
                "models": ["mock"],
                "metrics": ["execution_accuracy"],
                "mlflow": {"enabled": False},
            }
        )
    )

    examples = [
        _UniformExample(
            id="e1",
            dataset_name="spider",
            db_id="tiny",
            question="q",
            gold_sql="SELECT count(*) FROM users",
            db_path=fixture_db,
        )
    ]
    import evalforge.runner.orchestrator as orch_mod

    monkeypatch.setattr(orch_mod, "load_examples", lambda _cfg: examples)
    monkeypatch.setattr(
        orch_mod,
        "_default_adapter_factory",
        lambda _mid: MockAdapter(text="SELECT count(*) FROM users"),
    )

    out = tmp_path / "r.jsonl"
    result = CliRunner().invoke(
        cli,
        [
            "run",
            "--config",
            str(cfg_path),
            "--results-out",
            str(out),
            "--max-cost-usd",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
