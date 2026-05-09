"""``pass_rate`` -- the headline binary metric for code generation.

Scores 1.0 iff the candidate code passes its associated test
assertions, 0.0 otherwise. The actual code execution lives in
``evalforge.execution.python_sandbox`` (subprocess + wall-clock
timeout); this metric is a thin shim that:

1. Pulls ``test_code`` and ``entry_point`` from ``ctx`` (populated
   by the HumanEval loader branch in the orchestrator).
2. Calls ``run_python_tests`` with a default 10-second timeout.
3. Returns a ``MetricResult`` whose ``details`` carry the same
   diagnostic fields the SQL ``ExecutionAccuracy`` metric uses
   (``error_class``, ``predicted_error``, ``predicted_timed_out``,
   ``predicted_latency_ms``) so the dashboard's drill-down panes
   render uniformly across domains.

This is structurally the code-gen sibling of ``ExecutionAccuracy``:
both are binary, both wrap a sandboxed execution layer, both
classify errors so failures can be sliced without re-running.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from evalforge.execution.python_sandbox import CodeRunResult, run_python_tests
from evalforge.metrics.base import MetricResult


class PassRateMetric:
    """Binary code-pass-rate metric for HumanEval-shaped benchmarks."""

    name = "pass_rate"

    def __init__(self, *, timeout_s: float = 10.0, memory_mb: int = 256) -> None:
        self._timeout_s = timeout_s
        self._memory_mb = memory_mb

    def __call__(
        self,
        prediction: str,
        gold: str,
        ctx: Mapping[str, Any],
    ) -> MetricResult:
        """Return 1.0 iff ``prediction`` passes the test in ``ctx['test_code']``."""
        try:
            test_code = ctx["test_code"]
            entry_point = ctx["entry_point"]
        except KeyError as e:
            # Loud failure rather than silent zero -- a misconfigured
            # config that omits these would otherwise look like the
            # model is failing every example.
            raise KeyError(
                f"pass_rate metric requires {e.args[0]!r} in ctx; "
                "this is populated by the HumanEval loader branch in the "
                "orchestrator. Did you wire your loader to set task_data?"
            ) from e

        run: CodeRunResult = run_python_tests(
            candidate_code=prediction,
            test_code=test_code,
            entry_point=entry_point,
            timeout_s=self._timeout_s,
            memory_mb=self._memory_mb,
        )

        score = 1.0 if run.passed else 0.0
        details = {
            "error_class": _classify(run),
            "predicted_error": run.error,
            "predicted_timed_out": run.timed_out,
            "predicted_latency_ms": run.elapsed_ms,
            "predicted_stdout_truncated": run.stdout,
        }
        return MetricResult(score=score, details=details)


def _classify(run: CodeRunResult) -> str | None:
    """Match ExecutionAccuracy's ``error_class`` taxonomy so ``ExecutionAccuracy`` so the
    dashboard's failure-class breakdown groups consistently across
    SQL and code-gen runs."""
    if run.passed:
        return None
    if run.timed_out:
        return "predicted_timeout"
    if run.error and "SyntaxError" in run.error:
        return "predicted_error"
    return "wrong"
