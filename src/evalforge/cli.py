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


if __name__ == "__main__":
    cli()
