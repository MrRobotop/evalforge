"""Synthesize the CI regression-gate fixture JSONLs.

These fixtures back the GitHub Actions workflow ``eval-regression.yml``
which exercises the full PR-comment path on every contribution. We
keep them deterministic and committed because the CI workflow must
run on forks (no secrets, no datasets).

Two outputs:

- ``baselines/ci_smoke.jsonl``: the "main" baseline. 20 mock-A rows
  all correct (EA=1.0), and 20 mock-B rows all wrong (EA=0.0). Total
  accuracy 0.5 -- a believable mid-tier number.
- ``tests/fixtures/ci_regression_demo.jsonl``: candidate that
  *regresses* mock-A from 20/20 to 5/20 (15 newly-failed). At n=20
  the McNemar p-value is ~0.0001, well below alpha=0.05 -- so the
  gate trips. n=5 wasn't enough (p=0.125 even at 4/0 discordance);
  the gate's statistical honesty would mask the demo otherwise.

Run from the repo root:

    uv run python scripts/build_ci_fixtures.py

Re-run only when the gate's input contract changes; the JSONLs are
otherwise checked into git.
"""

from __future__ import annotations

import json
from pathlib import Path

from evalforge.runner.result import Result


def _r(*, model_id: str, example_id: str, score: float) -> Result:
    return Result(
        run_id="ci-fixture",
        run_name="ci-fixture",
        example_id=example_id,
        dataset_name="fixture",
        db_id="tiny",
        model_id=model_id,
        prompt_version="generation.v1",
        question=f"q_{example_id}",
        gold_sql="SELECT count(*) FROM users",
        raw_response="SELECT count(*) FROM users" if score == 1.0 else "SELECT 1",
        predicted_sql="SELECT count(*) FROM users" if score == 1.0 else "SELECT 1",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.0,
        latency_ms=0.0,
        cached=False,
        metric_scores={"execution_accuracy": score, "exact_set_match": score},
    )


def _write_jsonl(path: Path, rows: list[Result]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.model_dump(), default=str) + "\n")


N = 20


def build_baseline() -> list[Result]:
    rows = [_r(model_id="mock-A", example_id=f"e{i}", score=1.0) for i in range(N)] + [
        _r(model_id="mock-B", example_id=f"e{i}", score=0.0) for i in range(N)
    ]
    return rows


def build_regression_candidate() -> list[Result]:
    """mock-A regresses from 20/20 to 5/20; mock-B unchanged.

    At n=20 with 15/0 discordant pairs the exact-binomial McNemar
    p-value is ~6e-5, comfortably below alpha=0.05.
    """
    rows: list[Result] = []
    rows.extend(_r(model_id="mock-A", example_id=f"e{i}", score=1.0) for i in range(5))
    rows.extend(_r(model_id="mock-A", example_id=f"e{i}", score=0.0) for i in range(5, N))
    rows.extend(_r(model_id="mock-B", example_id=f"e{i}", score=0.0) for i in range(N))
    return rows


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    _write_jsonl(repo / "baselines" / "ci_smoke.jsonl", build_baseline())
    _write_jsonl(
        repo / "tests" / "fixtures" / "ci_regression_demo.jsonl",
        build_regression_candidate(),
    )
    print("wrote baselines/ci_smoke.jsonl and tests/fixtures/ci_regression_demo.jsonl")


if __name__ == "__main__":
    main()
