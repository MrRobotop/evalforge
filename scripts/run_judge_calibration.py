"""Run LLM judge configurations against a hand-labeled calibration set.

For each configured judge ``model_id:prompt_version`` pair, runs the
judge on every labeled example and computes a ``JudgeAgreement`` (kappa,
percent agreement, FP/FN rates, abstention count). Prints a summary
table to stdout and optionally writes a markdown report.

Usage::

    uv run python scripts/run_judge_calibration.py \\
        data/calibration/spider_50.jsonl \\
        --judge-spec gpt-4o-mini:zero_shot.v1 \\
        --judge-spec gpt-4o-mini:rubric.v1 \\
        --judge-spec claude-haiku-4-5-20251001:rubric.v1 \\
        --report-out results/judge_calibration_2026-05-08.md
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import click


def parse_judge_spec(spec: str) -> tuple[str, str]:
    """``"model_id:prompt_version"`` → ``(model_id, prompt_version)``.

    The first ``:`` separates them; subsequent colons are part of the
    model_id (e.g. ``"ollama/qwen2.5-coder:32b:rubric.v1"``).
    """
    if ":" not in spec:
        raise ValueError(f"judge spec {spec!r} must look like 'model_id:prompt_version'")
    model_id, _, prompt_version = spec.rpartition(":")
    return model_id, prompt_version


def load_labeled(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def render_report_markdown(
    summaries: list[dict[str, object]],
) -> str:
    """One row per judge config; columns kappa, %agreement, FPR, FNR, abstain."""
    lines = [
        "# Judge calibration report",
        "",
        "| Judge | n | kappa | % agree | FPR | FNR | abstained |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            "| {judge_id} | {n_total} | {kappa} | {pa} | {fpr} | {fnr} | {abstain} |".format(
                judge_id=s["judge_id"],
                n_total=s["n_total"],
                kappa=_fmt(s["kappa"]),
                pa=_fmt(s["percent_agreement"]),
                fpr=_fmt(s["false_positive_rate"]),
                fnr=_fmt(s["false_negative_rate"]),
                abstain=s["n_abstained"],
            )
        )
    lines.append("")
    lines.append(
        "Best config (highest kappa among non-NaN): "
        + (_best_config(summaries) or "n/a — all kappas were NaN")
    )
    return "\n".join(lines) + "\n"


def _fmt(x: float) -> str:
    import math

    if isinstance(x, float) and math.isnan(x):
        return "nan"
    return f"{x:.3f}"


def _best_config(summaries: list[dict[str, object]]) -> str | None:
    import math

    valid = [s for s in summaries if not math.isnan(float(s["kappa"]))]
    if not valid:
        return None
    best = max(valid, key=lambda s: float(s["kappa"]))
    return f"{best['judge_id']} (kappa={_fmt(best['kappa'])})"


async def _run_one_judge_on_set(
    judge_spec: str,
    labeled: list[dict[str, object]],
) -> dict[str, object]:
    from evalforge.adapters.litellm_adapter import LiteLLMAdapter
    from evalforge.judges.llm_judge import LLMJudge
    from evalforge.judges.prompts import ALL_PROMPTS
    from evalforge.metrics.agreement import evaluate_judge

    model_id, prompt_version = parse_judge_spec(judge_spec)
    if prompt_version not in ALL_PROMPTS:
        raise ValueError(
            f"unknown prompt_version {prompt_version!r}; choices: {sorted(ALL_PROMPTS)}"
        )
    adapter = LiteLLMAdapter(model_id)
    judge = LLMJudge(adapter=adapter, prompt=ALL_PROMPTS[prompt_version])

    judge_calls = [
        judge.judge(
            question=str(row["question"]),
            gold_sql=str(row["gold_sql"]),
            predicted_sql=str(row["predicted_sql"]),
        )
        for row in labeled
    ]
    verdicts = await asyncio.gather(*judge_calls)
    judge_labels = [v.correct for v in verdicts]
    human_labels = [bool(row["human_label"]) for row in labeled]
    agreement = evaluate_judge(judge_labels, human_labels)

    return {
        "judge_id": judge.judge_id,
        **agreement.model_dump(),
    }


@click.command()
@click.argument(
    "labels_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--judge-spec",
    "judge_specs",
    multiple=True,
    required=True,
    help="model_id:prompt_version. Repeat for multiple configs.",
)
@click.option(
    "--report-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional markdown report path.",
)
def cli(labels_path: Path, judge_specs: tuple[str, ...], report_out: Path | None) -> None:
    """Run judge configs against a labeled calibration set."""
    labeled = load_labeled(labels_path)
    if not labeled:
        click.echo("calibration set is empty", err=True)
        raise SystemExit(1)

    summaries = []
    for spec in judge_specs:
        click.echo(f"running {spec} on {len(labeled)} examples ...")
        summary = asyncio.run(_run_one_judge_on_set(spec, labeled))
        summaries.append(summary)

    report = render_report_markdown(summaries)
    click.echo(report)
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(report)
        click.echo(f"wrote report to {report_out}")


if __name__ == "__main__":
    cli()
