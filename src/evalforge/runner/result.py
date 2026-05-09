"""Per-example orchestrator result.

One ``Result`` per (example, model) pair. Aggregation happens in the
stats layer; this object is the audit trail. The runner writes the
full ``list[Result]`` to disk as a JSONL artifact and uploads it to
MLflow when configured.

Field-by-field design notes:

- ``run_id`` and ``run_name`` come from the orchestrator's MLflow run
  context; downstream filtering by run is the most common slice.
- ``prompt_version`` is recorded so accuracy shifts after a prompt
  edit can be attributed cleanly.
- ``raw_response`` is the full LLM output. ``predicted_sql`` is the
  result of ``extract_sql(raw_response)``. Storing both lets us tell
  apart "model produced bad SQL" from "extractor failed to find SQL".
- ``cached`` is preserved from the underlying ``ModelResponse`` so the
  cost dashboard can split spend into "incremental this run" vs
  "lifetime".
- ``metric_scores`` is the headline number per metric; ``metric_details``
  is the diagnostic dict (failure class, equivalence reason, per-clause
  F1, canonical forms). Both map by metric name so the schema is
  metric-agnostic.
- ``judge_verdicts`` is a list because an experiment may run an
  ensemble of judges; each entry is one ``JudgeVerdict.model_dump()``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class Result(BaseModel):
    """One orchestrator result row.

    Notes on field naming (Phase 12 generalisation):

    - ``prediction`` and ``gold`` were renamed from ``predicted_sql`` and
      ``gold_sql`` so the type can carry results from any domain the
      harness supports (text-to-SQL, code generation on HumanEval, ...).
      For Spider/BIRD they hold SQL strings; for HumanEval they hold
      Python code (predicted) and the canonical reference solution (gold).
    - ``db_id`` is reused as a generic source-identifier field across
      domains: a SQLite db_id for SQL benchmarks, a ``task_id`` like
      ``HumanEval/0`` for code generation. The dashboard treats it as
      an opaque string in non-SQL views.
    - ``question`` is the user-facing prompt regardless of domain (a
      natural-language query for SQL, a function signature + docstring
      for HumanEval).
    """

    # Identifiers
    run_id: str = ""
    run_name: str = ""
    example_id: str
    dataset_name: str
    db_id: str

    # Generation
    model_id: str
    prompt_version: str
    question: str
    gold: str
    raw_response: str
    prediction: str

    # Cost / latency
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    latency_ms: float
    cached: bool

    # Metrics
    metric_scores: dict[str, float] = {}
    metric_details: dict[str, dict[str, Any]] = {}

    # Optional judge verdicts
    judge_verdicts: list[dict[str, Any]] = []

    model_config = ConfigDict(frozen=True)


def aggregate_metric_scores(
    results: list[Result],
) -> dict[tuple[str, str], dict[str, float]]:
    """Per (model_id, metric_name) mean score.

    Returns ``{(model_id, metric_name): {"mean": float, "n": int}}``.
    Bootstrap CIs and other statistical reporting live in
    ``src/evalforge/stats/`` (Phase 8); this is the simplest aggregation
    that's still correct.
    """
    by_key: dict[tuple[str, str], list[float]] = {}
    for r in results:
        for metric_name, score in r.metric_scores.items():
            by_key.setdefault((r.model_id, metric_name), []).append(score)

    out: dict[tuple[str, str], dict[str, float]] = {}
    for key, scores in by_key.items():
        out[key] = {"mean": sum(scores) / len(scores), "n": len(scores)}
    return out


def total_cost_usd(results: list[Result]) -> float:
    """Sum of ``cost_usd`` skipping ``None`` values.

    ``None`` means pricing.yaml didn't have an entry; those calls are
    excluded from the cost roll-up rather than zeroed (zeroing would
    lie in dashboards). The orchestrator surfaces the missing-pricing
    count separately.
    """
    return sum(r.cost_usd for r in results if r.cost_usd is not None)
