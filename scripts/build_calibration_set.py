"""Build a calibration set for the LLM judge.

Strategy: take N random Spider dev examples; for half of them keep the
gold SQL as the "predicted" SQL (likely-correct labels); for the other
half perturb the gold to produce SQL that differs in a documented way
(likely-incorrect labels, but the user decides). Present each item to
the user one at a time and record y/n labels into a JSONL file.

Usage::

    uv run python scripts/build_calibration_set.py --out data/calibration/spider_50.jsonl --n 50

Output JSONL schema (one object per line)::

    {
      "id": "spider_<db>_<seq>",
      "db_id": "<db>",
      "question": "...",
      "gold_sql": "...",
      "predicted_sql": "...",        # gold or perturbed gold
      "perturbation": "none" | "<strategy_name>",
      "human_label": true | false
    }
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Callable
from pathlib import Path

import click


# Perturbation strategies. Each takes a gold SQL string and returns
# a (strategy_name, perturbed_sql) tuple. Order matters: we cycle through
# them so a calibration set with N=10 and 5 to-be-perturbed items uses
# different strategies rather than 5 copies of one.
def _flip_first_gt(g: str) -> str:
    return g.replace(">", "<", 1) if ">" in g else g + " AND 1=0"


def _add_always_false(g: str) -> str:
    return g + " AND 1=0"


def _replace_count_star_with_count_one(g: str) -> str:
    if "count(*)" in g.lower():
        # Best-effort case-insensitive replace.
        i = g.lower().find("count(*)")
        return g[:i] + "count(1)" + g[i + len("count(*)") :]
    return g + " AND 1=0"


def _drop_first_select_column(g: str) -> str:
    # Heuristic: if "SELECT a, b FROM ..." → "SELECT b FROM ..."
    lower = g.lower()
    from_idx = lower.find(" from ")
    if not lower.startswith("select ") or from_idx < 0:
        return g + " AND 1=0"
    head, tail = g[:from_idx], g[from_idx:]  # tail starts with " from ..."
    if "," not in head:
        return g + " AND 1=0"
    cols = [c.strip() for c in head[len("select ") :].split(",")]
    return "SELECT " + ", ".join(cols[1:]) + tail


_PERTURBATIONS: list[tuple[str, Callable[[str], str]]] = [
    ("flip_first_gt", _flip_first_gt),
    ("add_always_false", _add_always_false),
    ("count_star_to_count_one", _replace_count_star_with_count_one),
    ("drop_first_select_column", _drop_first_select_column),
]


def perturb(gold_sql: str, strategy: str) -> str:
    """Apply a named perturbation strategy. Returns the perturbed SQL."""
    for name, fn in _PERTURBATIONS:
        if name == strategy:
            return fn(gold_sql)
    raise ValueError(f"unknown strategy: {strategy!r}")


def build_items(
    examples: list[dict[str, object]],
    n: int,
    seed: int,
) -> list[dict[str, object]]:
    """Pick N items, alternate gold-as-predicted with perturbed-gold."""
    # Calibration sampling is not security-sensitive; deterministic
    # pseudo-random is exactly what we want.
    rng = random.Random(seed)  # noqa: S311
    sample = rng.sample(examples, min(n, len(examples)))
    items: list[dict[str, object]] = []
    for i, ex in enumerate(sample):
        gold_sql = str(ex["gold_sql"])
        if i % 2 == 0:
            predicted_sql = gold_sql
            perturbation = "none"
        else:
            strategy_name, fn = _PERTURBATIONS[(i // 2) % len(_PERTURBATIONS)]
            predicted_sql = fn(gold_sql)
            perturbation = strategy_name
        items.append(
            {
                "id": ex["id"],
                "db_id": ex["db_id"],
                "question": ex["question"],
                "gold_sql": gold_sql,
                "predicted_sql": predicted_sql,
                "perturbation": perturbation,
            }
        )
    return items


def _prompt_label(item: dict[str, object], idx: int, total: int) -> bool | None:
    """Ask the user for a label. Returns True/False, or None to skip."""
    click.echo()
    click.secho(f"=== Example {idx + 1} / {total} ===", fg="cyan", bold=True)
    click.echo(f"db_id: {item['db_id']}")
    click.echo(f"question: {item['question']}")
    click.secho("gold_sql:", fg="green")
    click.echo(f"  {item['gold_sql']}")
    click.secho("predicted_sql:", fg="yellow")
    click.echo(f"  {item['predicted_sql']}")
    click.echo(f"(perturbation hint: {item['perturbation']})")
    while True:
        ans = (
            click.prompt(
                "Is the predicted SQL semantically correct? [y/n/s=skip/q=quit]",
                type=str,
                default="",
                show_default=False,
            )
            .strip()
            .lower()
        )
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        if ans in ("s", "skip"):
            return None
        if ans in ("q", "quit"):
            click.echo("quit requested.")
            sys.exit(0)
        click.echo("  please type y, n, s, or q")


@click.command()
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Where to write the labeled JSONL.",
)
@click.option("--n", type=int, default=50, help="Number of examples to label.")
@click.option("--seed", type=int, default=42, help="Sampling seed.")
def cli(out: Path, n: int, seed: int) -> None:
    """Interactive calibration-set builder."""
    from evalforge.data.loaders import load_spider_dev

    examples = load_spider_dev()
    raw_items = build_items(
        [
            {
                "id": e.id,
                "db_id": e.db_id,
                "question": e.question,
                "gold_sql": e.gold_sql,
            }
            for e in examples
        ],
        n=n,
        seed=seed,
    )

    labeled: list[dict[str, object]] = []
    for idx, item in enumerate(raw_items):
        label = _prompt_label(item, idx, len(raw_items))
        if label is None:
            continue
        labeled.append({**item, "human_label": label})

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for entry in labeled:
            f.write(json.dumps(entry) + "\n")

    click.secho(f"\nWrote {len(labeled)} labeled examples to {out}", fg="green")


if __name__ == "__main__":
    cli()
