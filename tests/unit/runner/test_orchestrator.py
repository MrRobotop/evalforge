"""Orchestrator unit tests — uses MockAdapter, no real network."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalforge.runner.config import RunConfig
from evalforge.runner.mock import MockAdapter
from evalforge.runner.orchestrator import (
    Orchestrator,
    _default_adapter_factory,
    _UniformExample,
)


@pytest.mark.fast
def test_default_adapter_factory_returns_mock_for_mock_id() -> None:
    """The CI workflow runs without API keys -- this is the contract
    that lets ``models: [mock]`` work in a config."""
    adapter = _default_adapter_factory("mock")
    assert isinstance(adapter, MockAdapter)


@pytest.mark.fast
def test_default_adapter_factory_recognises_mock_canned_text() -> None:
    """``mock:<sql>`` lets a config pin the canned response so the
    smoke run produces a *known* execution-accuracy mix without
    hardcoding it in the codebase."""
    adapter = _default_adapter_factory("mock:SELECT 42")
    assert isinstance(adapter, MockAdapter)
    # Internal field is OK to assert on here -- it's part of how the
    # CI smoke pins its expected SQL.
    assert adapter._text == "SELECT 42"  # type: ignore[attr-defined]


_FIXTURE_DB = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"


def _example(
    *,
    id: str = "tiny_e1",
    question: str = "How many users?",
    gold: str = "SELECT count(*) FROM users",
) -> _UniformExample:
    return _UniformExample(
        id=id,
        dataset_name="spider",
        db_id="tiny",
        question=question,
        gold=gold,
        db_path=_FIXTURE_DB,
    )


def _config(**overrides: object) -> RunConfig:
    base: dict[str, object] = {
        "name": "test",
        "dataset": "spider",
        "models": ["mock-A"],
        "metrics": ["execution_accuracy", "exact_set_match", "component_match"],
        "mlflow": {"enabled": False},
    }
    base.update(overrides)
    return RunConfig(**base)


@pytest.mark.fast
async def test_orchestrator_returns_one_result_per_example_and_model() -> None:
    examples = [_example(id="e1"), _example(id="e2"), _example(id="e3")]
    cfg = _config(models=["m1", "m2"])
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda mid: MockAdapter(model_id=mid, text="SELECT count(*) FROM users"),
        examples=examples,
    )
    results = await orch.run()
    assert len(results) == 3 * 2
    assert {r.example_id for r in results} == {"e1", "e2", "e3"}
    assert {r.model_id for r in results} == {"m1", "m2"}


@pytest.mark.fast
async def test_results_are_sorted_by_model_then_example_id() -> None:
    examples = [_example(id="e3"), _example(id="e1"), _example(id="e2")]
    cfg = _config(models=["mZ", "mA"])
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda mid: MockAdapter(model_id=mid, text="SELECT count(*) FROM users"),
        examples=examples,
    )
    results = await orch.run()
    keys = [(r.model_id, r.example_id) for r in results]
    assert keys == sorted(keys)


@pytest.mark.fast
async def test_correct_prediction_scores_one_on_ea() -> None:
    examples = [_example(id="e1", gold="SELECT count(*) FROM users")]
    cfg = _config(metrics=["execution_accuracy"])
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda mid: MockAdapter(text="SELECT count(*) FROM users"),
        examples=examples,
    )
    [result] = await orch.run()
    assert result.metric_scores["execution_accuracy"] == 1.0
    assert result.metric_details["execution_accuracy"]["error_class"] is None


@pytest.mark.fast
async def test_wrong_prediction_scores_zero_on_ea() -> None:
    # Gold returns 3 rows; predicted returns a single scalar. The result
    # sets are unambiguously different (different column counts and row
    # counts), so EA must be 0 regardless of the column-name caveat.
    examples = [_example(id="e1", gold="SELECT id FROM users")]
    cfg = _config(metrics=["execution_accuracy"])
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda mid: MockAdapter(text="SELECT count(*) FROM users"),
        examples=examples,
    )
    [result] = await orch.run()
    assert result.metric_scores["execution_accuracy"] == 0.0
    assert result.metric_details["execution_accuracy"]["error_class"] == "wrong"


@pytest.mark.fast
async def test_per_question_canned_responses() -> None:
    e1 = _example(id="e1", question="Q1", gold="SELECT 1")
    e2 = _example(id="e2", question="Q2", gold="SELECT 2")
    cfg = _config(metrics=["exact_set_match"])
    adapter = MockAdapter(
        responses_by_question={"Q1": "SELECT 1", "Q2": "SELECT_WRONG 2"},
    )
    orch = Orchestrator(cfg, adapter_factory=lambda _m: adapter, examples=[e1, e2])
    results = await orch.run()
    by_id = {r.example_id: r for r in results}
    assert by_id["e1"].metric_scores["exact_set_match"] == 1.0
    assert by_id["e2"].metric_scores["exact_set_match"] == 0.0


@pytest.mark.fast
async def test_extract_sql_strips_fences_in_results() -> None:
    examples = [_example(id="e1", gold="SELECT count(*) FROM users")]
    cfg = _config(metrics=["execution_accuracy"])
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda _m: MockAdapter(text="```sql\nSELECT count(*) FROM users\n```"),
        examples=examples,
    )
    [result] = await orch.run()
    assert result.prediction == "SELECT count(*) FROM users"
    assert "```" in result.raw_response  # raw is preserved
    assert result.metric_scores["execution_accuracy"] == 1.0


@pytest.mark.fast
async def test_sample_size_subsamples_deterministically() -> None:
    examples = [_example(id=f"e{i:03d}") for i in range(10)]
    cfg_a = _config(sample_size=3, seed=42)
    cfg_b = _config(sample_size=3, seed=42)
    cfg_c = _config(sample_size=3, seed=99)
    factory = lambda _m: MockAdapter(text="SELECT count(*) FROM users")  # noqa: E731

    a = await Orchestrator(cfg_a, adapter_factory=factory, examples=examples).run()
    b = await Orchestrator(cfg_b, adapter_factory=factory, examples=examples).run()
    c = await Orchestrator(cfg_c, adapter_factory=factory, examples=examples).run()

    ids_a = sorted(r.example_id for r in a)
    ids_b = sorted(r.example_id for r in b)
    ids_c = sorted(r.example_id for r in c)
    assert ids_a == ids_b  # same seed → same sample
    assert ids_a != ids_c  # different seed → different sample
    assert len(ids_a) == 3


@pytest.mark.fast
async def test_progress_callback_invoked_per_example() -> None:
    examples = [_example(id=f"e{i}") for i in range(4)]
    cfg = _config(models=["m1", "m2"])
    factory = lambda mid: MockAdapter(  # noqa: E731
        model_id=mid, text="SELECT count(*) FROM users"
    )
    orch = Orchestrator(cfg, adapter_factory=factory, examples=examples)
    calls: list[tuple[int, int, float]] = []
    await orch.run(on_progress=lambda done, total, cost: calls.append((done, total, cost)))
    # 2 models x 4 examples = 8 calls.
    assert len(calls) == 8
    # Final call shows all complete and total = 8.
    assert calls[-1][0] == 8
    assert calls[-1][1] == 8


@pytest.mark.fast
async def test_running_cost_aggregates_skipping_none() -> None:
    examples = [_example(id="e1"), _example(id="e2")]
    cfg = _config(metrics=["execution_accuracy"])
    # MockAdapter reports cost_usd=0.0; running cost stays at 0.
    factory = lambda _m: MockAdapter(text="SELECT count(*) FROM users")  # noqa: E731
    orch = Orchestrator(cfg, adapter_factory=factory, examples=examples)
    last = [0.0]
    await orch.run(on_progress=lambda _d, _t, c: last.__setitem__(0, c))
    assert last[0] == 0.0


@pytest.mark.fast
async def test_result_carries_prompt_version_from_config() -> None:
    examples = [_example(id="e1")]
    cfg = _config(metrics=["execution_accuracy"], prompt_version="generation.v1")
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda _m: MockAdapter(text="SELECT count(*) FROM users"),
        examples=examples,
    )
    [result] = await orch.run()
    assert result.prompt_version == "generation.v1"


@pytest.mark.fast
async def test_judges_invoked_when_configured() -> None:
    from evalforge.judges.base import Judge, JudgeVerdict

    class _StubJudge(Judge):
        judge_id = "stub-judge+rubric.v1"

        async def judge(
            self,
            *,
            question: str,
            gold_sql: str,
            predicted_sql: str,
            schema_text: str = "",
        ) -> JudgeVerdict:
            # Marks correct iff prediction matches gold exactly (silly but
            # deterministic for testing wiring).
            return JudgeVerdict(
                correct=(predicted_sql.strip() == gold_sql.strip()),
                prompt_version="rubric.v1",
                judge_id=self.judge_id,
                reasoning="stub",
            )

    examples = [_example(id="e1", gold="SELECT count(*) FROM users")]
    cfg = _config(judges=["whatever:rubric.v1"], metrics=["execution_accuracy"])
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda _m: MockAdapter(text="SELECT count(*) FROM users"),
        judge_factory=lambda _spec: _StubJudge(),
        examples=examples,
    )
    [result] = await orch.run()
    assert len(result.judge_verdicts) == 1
    assert result.judge_verdicts[0]["correct"] is True
    assert result.judge_verdicts[0]["judge_id"] == "stub-judge+rubric.v1"


@pytest.mark.fast
async def test_metric_details_persist_into_result() -> None:
    examples = [_example(id="e1", gold="SELECT count(*) FROM users")]
    cfg = _config(metrics=["execution_accuracy", "exact_set_match"])
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda _m: MockAdapter(text="SELECT count(*) FROM users"),
        examples=examples,
    )
    [result] = await orch.run()
    assert "error_class" in result.metric_details["execution_accuracy"]
    assert "predicted_canonical" in result.metric_details["exact_set_match"]


@pytest.mark.fast
async def test_humaneval_branch_runs_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end HumanEval smoke: a mock adapter that returns the
    canonical solution should produce pass_rate=1.0. Exercises the
    non-SQL branch of the orchestrator: no schema, extract_python,
    no judges, ctx populated from task_data."""
    from evalforge.runner.config import RunConfig
    from evalforge.runner.mock import MockAdapter
    from evalforge.runner.orchestrator import Orchestrator, _UniformExample

    # The "gold" candidate code that solves the canonical add-task.
    gold_code = "def add(a, b):\n    return a + b\n"
    test_code = (
        "def check(candidate):\n"
        "    assert candidate(1, 2) == 3\n"
        "    assert candidate(0, 0) == 0\n"
        "check(add)\n"
    )

    examples = [
        _UniformExample(
            id="HumanEval/0",
            dataset_name="humaneval",
            db_id="HumanEval/0",
            question='def add(a, b):\n    """Return a + b."""\n',
            gold=gold_code,
            db_path=None,
            task_data={"test_code": test_code, "entry_point": "add"},
        )
    ]
    cfg = RunConfig(
        name="he-smoke",
        dataset="humaneval",
        models=["m1"],
        metrics=["pass_rate"],
        prompt_version="humaneval.v1",
        mlflow={"enabled": False},
    )
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda _m: MockAdapter(text=gold_code),
        examples=examples,
    )
    [result] = await orch.run()
    assert result.metric_scores["pass_rate"] == 1.0
    assert result.dataset_name == "humaneval"
    assert result.prediction.strip() == gold_code.strip()
    # No judges configured + non-SQL domain -> no verdicts.
    assert result.judge_verdicts == []


@pytest.mark.fast
async def test_humaneval_strips_python_code_fence_in_extraction() -> None:
    """LLMs commonly wrap Python in ```python fences; extract_python
    must strip them before the sandbox tries to exec the snippet."""
    from evalforge.runner.config import RunConfig
    from evalforge.runner.mock import MockAdapter
    from evalforge.runner.orchestrator import Orchestrator, _UniformExample

    fenced = "```python\ndef add(a, b):\n    return a + b\n```"
    examples = [
        _UniformExample(
            id="HumanEval/0",
            dataset_name="humaneval",
            db_id="HumanEval/0",
            question="def add(a, b):\n    pass\n",
            gold="def add(a, b):\n    return a + b\n",
            db_path=None,
            task_data={
                "test_code": "assert add(1, 2) == 3\n",
                "entry_point": "add",
            },
        )
    ]
    cfg = RunConfig(
        name="he-fence",
        dataset="humaneval",
        models=["m1"],
        metrics=["pass_rate"],
        prompt_version="humaneval.v1",
        mlflow={"enabled": False},
    )
    orch = Orchestrator(
        cfg,
        adapter_factory=lambda _m: MockAdapter(text=fenced),
        examples=examples,
    )
    [result] = await orch.run()
    assert result.metric_scores["pass_rate"] == 1.0
    # The fence is gone in the persisted prediction.
    assert "```" not in result.prediction
    # The raw response is preserved for the dashboard's drill-down.
    assert "```" in result.raw_response
