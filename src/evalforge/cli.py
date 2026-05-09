"""``evalforge`` console-script entry point.

Subcommands:

- ``evalforge run --config path.yaml [--limit N] [--results-out path.jsonl]``

The ``run`` subcommand wires the orchestrator to the disk + MLflow
persistence layer with a rich progress bar that ticks running cost so
a runaway run gets noticed early.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import click


@click.group()
def cli() -> None:
    """evalforge — text-to-SQL evaluation harness."""


@cli.command(name="run")
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to a RunConfig YAML.",
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Override sample_size for a quick smoke run.",
)
@click.option(
    "--results-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("results/results.jsonl"),
    help="Where to write the per-example JSONL artifact.",
)
@click.option(
    "--max-cost-usd",
    type=float,
    default=0.0,
    help=(
        "Abort the run if the running cost exceeds this many USD. "
        "0 (default) disables the guardrail."
    ),
)
def run(config: Path, limit: int | None, results_out: Path, max_cost_usd: float) -> None:
    """Run an experiment from a YAML config."""
    from rich.console import Console
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        TextColumn,
        TimeElapsedColumn,
    )

    from evalforge.runner.config import load_run_config
    from evalforge.runner.cost_guardrail import (
        CostBudgetExceeded,
        compose_callbacks,
        make_guardrail,
    )
    from evalforge.runner.orchestrator import Orchestrator
    from evalforge.runner.tracking import (
        log_to_mlflow,
        stamp_results_with_run_id,
        write_results_jsonl,
    )

    cfg = load_run_config(config)
    if limit is not None:
        cfg = cfg.model_copy(update={"sample_size": limit})

    console = Console()
    console.print(
        f"[cyan]running[/cyan] [bold]{cfg.name}[/bold]: "
        f"dataset={cfg.dataset}, models={cfg.models}, "
        f"sample_size={cfg.sample_size or 'all'}, seed={cfg.seed}"
    )
    if max_cost_usd > 0:
        console.print(
            f"[yellow]cost guardrail[/yellow]: "
            f"will abort if running cost exceeds ${max_cost_usd:.2f}"
        )

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("[green]${task.fields[cost]:.4f}"),
        TimeElapsedColumn(),
        console=console,
    )

    guardrail = make_guardrail(max_cost_usd=max_cost_usd)

    with progress:
        task = progress.add_task("evaluating", total=None, cost=0.0)

        def _bar(completed: int, total: int, cost: float) -> None:
            progress.update(task, completed=completed, total=total, cost=cost)

        # Guardrail first so the bar doesn't update with the over-limit cost.
        on_progress = compose_callbacks(guardrail, _bar)

        orch = Orchestrator(cfg)
        try:
            results = asyncio.run(orch.run(on_progress=on_progress))
        except CostBudgetExceeded as e:
            console.print(f"[red]cost budget exceeded[/red]: {e}")
            console.print(
                "[red]aborting run[/red]; partial results were not persisted "
                "(re-run with --max-cost-usd 0 to disable the guardrail or "
                "raise the limit)."
            )
            raise SystemExit(1) from e

    jsonl_path = write_results_jsonl(results, results_out)
    console.print(f"[green]wrote[/green] {len(results)} results to {jsonl_path}")

    run_id = log_to_mlflow(
        config=cfg,
        results=results,
        results_jsonl_path=jsonl_path,
        config_yaml_path=config,
    )
    if run_id is not None:
        stamped = stamp_results_with_run_id(results, run_id=run_id, run_name=cfg.name)
        write_results_jsonl(stamped, results_out)
        console.print(f"[green]mlflow run[/green] id={run_id}")
    else:
        console.print("[yellow]mlflow disabled[/yellow]; skipping upload")


@cli.command(name="regression-gate")
@click.option(
    "--baseline",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Baseline run JSONL (e.g. baselines/<config>.jsonl).",
)
@click.option(
    "--candidate",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Candidate run JSONL (the PR's eval output).",
)
@click.option(
    "--metric",
    "metric_name",
    type=str,
    default="execution_accuracy",
    show_default=True,
)
@click.option(
    "--threshold",
    "regression_threshold",
    type=float,
    default=-0.02,
    show_default=True,
    help="Drop magnitude (signed; e.g. -0.02 = 2 pp drop) below which "
    "a candidate's accuracy counts as a regression.",
)
@click.option(
    "--alpha",
    "sig_alpha",
    type=float,
    default=0.05,
    show_default=True,
    help="Significance level for the paired test.",
)
@click.option("--baseline-label", type=str, default="baseline")
@click.option("--candidate-label", type=str, default="candidate")
@click.option("--mlflow-run-url", type=str, default=None)
@click.option("--candidate-artifact-url", type=str, default=None)
@click.option(
    "--comment-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write the rendered PR comment markdown to this path.",
)
def regression_gate(
    baseline: Path,
    candidate: Path,
    metric_name: str,
    regression_threshold: float,
    sig_alpha: float,
    baseline_label: str,
    candidate_label: str,
    mlflow_run_url: str | None,
    candidate_artifact_url: str | None,
    comment_out: Path | None,
) -> None:
    """Compare baseline and candidate runs; exit 1 on regression."""
    from rich.console import Console

    from evalforge.reporting.data import load_results_jsonl
    from evalforge.runner.regression_gate import compute_gate

    console = Console()
    base = load_results_jsonl(baseline)
    cand = load_results_jsonl(candidate)
    result = compute_gate(
        baseline=base,
        candidate=cand,
        metric_name=metric_name,
        regression_threshold=regression_threshold,
        sig_alpha=sig_alpha,
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        mlflow_run_url=mlflow_run_url,
        candidate_artifact_url=candidate_artifact_url,
    )

    color = {"regressed": "red", "improved": "green", "unchanged": "yellow"}[result.verdict]
    console.print(f"[{color}]verdict[/{color}]: {result.verdict}")
    for d in result.deltas:
        console.print(
            f"  - {d.model_id}: {d.baseline_mean:.3f} -> "
            f"{d.candidate_mean:.3f} (Δ {d.delta:+.3f}) "
            f"[{d.model_verdict}]"
        )

    if comment_out is not None:
        comment_out.parent.mkdir(parents=True, exist_ok=True)
        comment_out.write_text(result.rendered_comment, encoding="utf-8")
        console.print(f"[green]wrote PR comment to[/green] {comment_out}")

    raise SystemExit(result.exit_code)


@cli.command(name="post-pr-comment")
@click.option(
    "--body-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Path to the markdown file produced by 'regression-gate --comment-out'.",
)
@click.option("--repo", type=str, required=True, help="owner/name")
@click.option("--pr", "pr_number", type=int, required=True)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Print the comment to stdout instead of posting (also implied by "
    "EVALFORGE_PR_COMMENT_DRY_RUN=1).",
)
def post_pr_comment(
    body_file: Path,
    repo: str,
    pr_number: int,
    dry_run: bool,
) -> None:
    """Upsert the PR comment via the GitHub CLI."""
    import os

    from rich.console import Console

    console = Console()
    body = body_file.read_text(encoding="utf-8")

    if dry_run or os.environ.get("EVALFORGE_PR_COMMENT_DRY_RUN") == "1":
        console.print("[yellow]dry-run[/yellow]; skipping POST")
        click.echo(body)
        return

    from evalforge.reporting.github import upsert_pr_comment

    url = upsert_pr_comment(repo=repo, pr_number=pr_number, body=body)
    console.print(f"[green]posted[/green] {url or '(no html_url returned)'}")


@cli.command(name="update-baseline")
@click.option(
    "--from",
    "src",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Candidate run JSONL to promote as the new baseline.",
)
@click.option(
    "--to",
    "dst",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Destination baseline path (typically baselines/<config>.jsonl).",
)
def update_baseline(src: Path, dst: Path) -> None:
    """Promote a candidate run to be the new regression baseline.

    Validates the source has at least one parseable Result row, then
    copies. Run this manually after a known-good main merge -- *not*
    inside the PR workflow, because that would erase the regression
    signal."""
    import shutil

    from rich.console import Console

    from evalforge.reporting.data import load_results_jsonl

    console = Console()
    rows = load_results_jsonl(src)
    if not rows:
        console.print(f"[red]refusing to promote empty file[/red]: {src}")
        raise SystemExit(2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    console.print(f"[green]promoted[/green] {len(rows)} rows: {src} -> {dst}")


if __name__ == "__main__":
    cli()
