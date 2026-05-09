"""Async eval orchestrator.

Takes a ``RunConfig`` and a (small) catalog of factories — one for
adapters, one for judges — and runs the dataset x models x metrics
sweep. Output is a sorted list of ``Result`` rows; persistence
(disk JSONL, MLflow) is the caller's responsibility.

The orchestrator is *deterministic* given (config, dataset state, cache
state):

- Examples are sampled with ``random.Random(seed).sample(...)``.
- Per-example tasks may complete out of order, but the final result
  list is sorted by ``(model_id, example_id)`` before returning.
- The disk cache (Phase 3) is consulted automatically by every
  ``LiteLLMAdapter`` call; same prompt + model = cached response, so
  re-runs with the same config don't re-spend.

Cost transparency: an ``on_progress(completed, total, total_cost_usd)``
callback fires after every example finishes, so a CLI can render a
running cost ticker. Total cost skips ``None`` values (missing pricing).
"""

from __future__ import annotations

import asyncio
import random
import warnings
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalforge.adapters.base import ModelAdapter
from evalforge.adapters.litellm_adapter import LiteLLMAdapter
from evalforge.data.adversarial import load_adversarial_set
from evalforge.data.humaneval import load_humaneval
from evalforge.data.loaders import load_bird_dev, load_spider_dev
from evalforge.data.schema import SchemaIntrospector
from evalforge.judges.base import Judge
from evalforge.judges.llm_judge import LLMJudge
from evalforge.judges.prompts import ALL_PROMPTS
from evalforge.metrics.base import Metric, MetricResult
from evalforge.metrics.component import ComponentMatchMetric
from evalforge.metrics.exact_match import ExactSetMatchMetric
from evalforge.metrics.execution import ExecutionAccuracyMetric
from evalforge.metrics.pass_rate import PassRateMetric
from evalforge.runner.config import RunConfig
from evalforge.runner.prompts import ALL_GENERATION_PROMPTS
from evalforge.runner.prompts import extract_python as _extract_python
from evalforge.runner.prompts import extract_sql as _extract_sql
from evalforge.runner.result import Result

ProgressCallback = Callable[[int, int, float], None]
AdapterFactory = Callable[[str], ModelAdapter]
JudgeFactory = Callable[[str], Judge]


@dataclass(frozen=True)
class _UniformExample:
    """Loader-agnostic shape used inside the orchestrator.

    Generic across domains. ``db_path`` is ``None`` for non-SQL
    datasets; ``task_data`` carries domain-specific extras the
    orchestrator hands to metrics via the metric ``ctx`` parameter
    (e.g. ``test_code`` and ``entry_point`` for HumanEval).
    """

    id: str
    dataset_name: str
    db_id: str
    question: str
    gold: str
    db_path: Path | None = None
    task_data: dict[str, Any] = field(default_factory=dict)


_METRIC_REGISTRY: dict[str, Callable[[float], Metric]] = {
    "execution_accuracy": lambda timeout_s: ExecutionAccuracyMetric(timeout_s=timeout_s),
    "exact_set_match": lambda _ts: ExactSetMatchMetric(),
    "component_match": lambda _ts: ComponentMatchMetric(),
    "pass_rate": lambda timeout_s: PassRateMetric(timeout_s=timeout_s),
}


def _default_adapter_factory(model_id: str) -> ModelAdapter:
    """Resolve a config-level model id to a live adapter.

    Two flavours are recognised without API keys, used by CI smoke
    runs and contributors testing the harness end-to-end:

    - ``mock``                 -> ``MockAdapter`` returning ``SELECT 1``.
    - ``mock:<canned-sql>``    -> ``MockAdapter`` returning ``<canned-sql>``
                                  (everything after the first colon).

    Anything else routes to ``LiteLLMAdapter`` for real provider calls.
    """
    if model_id == "mock":
        from evalforge.runner.mock import MockAdapter

        return MockAdapter()
    if model_id.startswith("mock:"):
        from evalforge.runner.mock import MockAdapter

        canned = model_id.split(":", 1)[1]
        return MockAdapter(model_id=model_id, text=canned)
    return LiteLLMAdapter(model_id)


def _default_judge_factory(spec: str) -> Judge:
    model_id, _, prompt_version = spec.rpartition(":")
    return LLMJudge(
        adapter=LiteLLMAdapter(model_id),
        prompt=ALL_PROMPTS[prompt_version],
    )


def load_examples(config: RunConfig) -> list[_UniformExample]:
    """Resolve the configured dataset to a list of uniform examples."""
    if config.dataset == "spider":
        return [
            _UniformExample(
                id=e.id,
                dataset_name="spider",
                db_id=e.db_id,
                question=e.question,
                gold=e.gold_sql,
                db_path=e.db_path,
            )
            for e in load_spider_dev()
        ]
    if config.dataset == "bird":
        return [
            _UniformExample(
                id=e.id,
                dataset_name="bird",
                db_id=e.db_id,
                question=e.question,
                gold=e.gold_sql,
                db_path=e.db_path,
            )
            for e in load_bird_dev()
        ]
    if config.dataset == "humaneval":
        # HumanEval has no SQLite schema; db_path stays None, and the
        # canonical solution + test_code + entry_point flow through
        # task_data so the pass_rate metric can read them via ctx.
        return [
            _UniformExample(
                id=e.task_id,
                dataset_name="humaneval",
                db_id=e.task_id,
                question=e.prompt,
                gold=e.canonical_solution,
                db_path=None,
                task_data={
                    "test_code": e.test,
                    "entry_point": e.entry_point,
                },
            )
            for e in load_humaneval()
        ]
    if config.dataset == "adversarial":
        if config.adversarial_path is None:
            raise ValueError("adversarial_path is required when dataset='adversarial'")
        adv = load_adversarial_set(config.adversarial_path)
        # adversarial JSONLs don't carry db_path; resolve via Spider.
        spider_db_paths = {e.db_id: e.db_path for e in load_spider_dev()}
        out: list[_UniformExample] = []
        for e in adv:
            db_path = e.db_path or spider_db_paths.get(e.db_id)
            if db_path is None:
                warnings.warn(
                    f"adversarial example {e.id!r}: db_id {e.db_id!r} not found "
                    "in Spider; skipping",
                    stacklevel=2,
                )
                continue
            out.append(
                _UniformExample(
                    id=e.id,
                    dataset_name="adversarial",
                    db_id=e.db_id,
                    question=e.question,
                    gold=e.gold_sql,
                    db_path=db_path,
                )
            )
        return out
    raise ValueError(f"unknown dataset {config.dataset!r}")


def _sample(examples: list[_UniformExample], n: int | None, seed: int) -> list[_UniformExample]:
    if n is None or n >= len(examples):
        return examples
    return random.Random(seed).sample(examples, n)  # noqa: S311 (sampling, not crypto)


def _build_metrics(config: RunConfig) -> dict[str, Metric]:
    return {name: _METRIC_REGISTRY[name](config.timeout_s) for name in config.metrics}


class Orchestrator:
    """Run one experiment end-to-end and emit ``list[Result]``."""

    def __init__(
        self,
        config: RunConfig,
        *,
        adapter_factory: AdapterFactory | None = None,
        judge_factory: JudgeFactory | None = None,
        examples: list[_UniformExample] | None = None,
    ) -> None:
        self._config = config
        self._adapter_factory = adapter_factory or _default_adapter_factory
        self._judge_factory = judge_factory or _default_judge_factory
        self._examples_override = examples

        self._gen_prompt = ALL_GENERATION_PROMPTS[config.prompt_version]
        self._metrics = _build_metrics(config)

    async def run(
        self,
        *,
        on_progress: ProgressCallback | None = None,
    ) -> list[Result]:
        """Run the dataset x models x metrics sweep and return sorted ``Result`` rows."""
        all_examples = (
            self._examples_override
            if self._examples_override is not None
            else load_examples(self._config)
        )
        sampled = _sample(all_examples, self._config.sample_size, self._config.seed)

        adapters = {m: self._adapter_factory(m) for m in self._config.models}
        judges = [self._judge_factory(spec) for spec in self._config.judges]

        tasks: list[Awaitable[Result]] = [
            self._score_one(
                adapter=adapters[model_id],
                example=ex,
                model_id=model_id,
                judges=judges,
            )
            for model_id in self._config.models
            for ex in sampled
        ]

        results: list[Result] = []
        completed = 0
        total = len(tasks)
        running_cost = 0.0
        for coro in asyncio.as_completed(tasks):
            r = await coro
            results.append(r)
            completed += 1
            if r.cost_usd is not None:
                running_cost += r.cost_usd
            if on_progress is not None:
                on_progress(completed, total, running_cost)

        results.sort(key=lambda r: (r.model_id, r.example_id))
        return results

    async def _score_one(
        self,
        *,
        adapter: ModelAdapter,
        example: _UniformExample,
        model_id: str,
        judges: list[Judge],
    ) -> Result:
        # Branch on dataset family. SQL benchmarks (Spider/BIRD/adversarial)
        # need a schema_text and a SQL extractor; HumanEval skips both
        # and consumes example.task_data via the metric ctx.
        is_sql_domain = example.db_path is not None
        if is_sql_domain:
            schema_text = SchemaIntrospector(example.db_path).create_table_ddl()
        else:
            schema_text = ""

        user_message = self._gen_prompt.render(schema_text=schema_text, question=example.question)
        response = await adapter.complete(
            user_message,
            system=self._gen_prompt.system,
            temperature=0.0,
        )
        prediction = (
            _extract_sql(response.text) if is_sql_domain else _extract_python(response.text)
        )

        metric_ctx: dict[str, Any] = {
            "db_path": str(example.db_path) if example.db_path else None,
            **example.task_data,
        }
        metric_scores: dict[str, float] = {}
        metric_details: dict[str, dict] = {}
        for metric_name, metric in self._metrics.items():
            m_result: MetricResult = metric(prediction, example.gold, metric_ctx)
            metric_scores[metric_name] = m_result.score
            metric_details[metric_name] = dict(m_result.details)

        # Judges are SQL-specific today (their prompts assume SQL); skip
        # for non-SQL domains. Adding code-gen judges is a future hook.
        judge_verdicts: list[dict] = []
        if is_sql_domain:
            for judge in judges:
                v = await judge.judge(
                    question=example.question,
                    gold_sql=example.gold,
                    predicted_sql=prediction,
                    schema_text=schema_text,
                )
                judge_verdicts.append(v.model_dump())

        return Result(
            example_id=example.id,
            dataset_name=example.dataset_name,
            db_id=example.db_id,
            model_id=model_id,
            prompt_version=self._gen_prompt.version,
            question=example.question,
            gold=example.gold,
            raw_response=response.text,
            prediction=prediction,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
            latency_ms=response.latency_ms,
            cached=response.cached,
            metric_scores=metric_scores,
            metric_details=metric_details,
            judge_verdicts=judge_verdicts,
        )
