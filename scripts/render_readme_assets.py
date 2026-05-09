"""Render the README's headline assets from a results JSONL.

The README opens with three results-first artefacts:

1. A 5-models x execution-accuracy table with bootstrapped 95% CIs.
2. A cost / accuracy Pareto SVG.
3. A judge-vs-human kappa table (when judge verdicts are present).

This script generates all three from a single ``results/*.jsonl`` so
populating the README with real numbers later is mechanical:

    uv run python scripts/render_readme_assets.py \
        --results results/spider_dev_5model.jsonl

The outputs land under ``docs/assets/`` and are committed; the README
embeds them. Re-run after every fresh benchmark.

The script does NOT compute new metrics -- it consumes the per-example
scores already in the JSONL. Re-running on the same input is
deterministic (same bootstrap seed).
"""

from __future__ import annotations

from pathlib import Path

import click

from evalforge.reporting.data import (
    cost_quality_points,
    load_results_jsonl,
    summarize_run,
)
from evalforge.reporting.plots import plot_pareto


def _render_headline_table(rows: list[dict[str, object]]) -> str:
    """Return a markdown table of (model, metric, mean, 95% CI, n).

    Sorted by mean descending so the strongest model leads. CIs are
    method-labelled (Wilson / bootstrap) so a reader can tell at a
    glance which estimator we used.
    """
    if not rows:
        return _placeholder_table()

    rows_sorted = sorted(rows, key=lambda r: float(r["mean"]), reverse=True)
    out = ["| Model | Metric | Mean | 95% CI | n | Method |"]
    out.append("|---|---|---:|---|---:|---|")
    for r in rows_sorted:
        mean = float(r["mean"])
        lo = float(r["lo"])
        hi = float(r["hi"])
        out.append(
            f"| `{r['model_id']}` "
            f"| {r['metric_name']} "
            f"| {mean:.3f} "
            f"| [{lo:.3f}, {hi:.3f}] "
            f"| {r['n']} "
            f"| {r['method']} |"
        )
    return "\n".join(out)


def _placeholder_pareto_svg() -> str:
    """A minimal SVG so the README's <img> doesn't render a broken image
    while the real eval is still pending. Says exactly what it is."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 200" '
        'role="img" aria-labelledby="title desc">\n'
        '  <title id="title">Cost / Accuracy Pareto frontier (pending)</title>\n'
        '  <desc id="desc">Placeholder until the first 5-model Spider dev run lands.</desc>\n'
        '  <rect width="600" height="200" fill="#f5f5f5" stroke="#ccc"/>\n'
        '  <text x="300" y="95" text-anchor="middle" '
        'font-family="-apple-system, sans-serif" font-size="16" fill="#333">'
        "Pareto frontier — pending real-model run"
        "</text>\n"
        '  <text x="300" y="120" text-anchor="middle" '
        'font-family="-apple-system, sans-serif" font-size="12" fill="#777">'
        "scripts/render_readme_assets.py --results &lt;path&gt;"
        "</text>\n"
        "</svg>\n"
    )


def _placeholder_table() -> str:
    """Markdown table shape with explicit 'pending' cells so the README
    structure is correct before the real eval lands."""
    placeholder = (
        "| `<model-id>` | execution_accuracy | _pending_ | _pending_ | _pending_ | _pending_ |"
    )
    return (
        "| Model | Metric | Mean | 95% CI | n | Method |\n"
        "|---|---|---:|---|---:|---|\n"
        + ("\n".join([placeholder] * 5))
        + "\n\n_Run `uv run python scripts/render_readme_assets.py --results <path>` to populate._"
    )


@click.command()
@click.option(
    "--results",
    "results_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=False,
    default=None,
    help="Path to a results JSONL. Omit to emit placeholder assets.",
)
@click.option(
    "--metric",
    type=str,
    default="execution_accuracy",
    show_default=True,
    help="Metric whose per-model means populate the headline table.",
)
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("docs/assets"),
    show_default=True,
)
def main(results_path: Path | None, metric: str, out_dir: Path) -> None:
    """Render the README's headline assets to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    if results_path is None:
        click.echo("no --results given; writing placeholder assets")
        (out_dir / "headline_table.md").write_text(_placeholder_table() + "\n", encoding="utf-8")
        (out_dir / "judge_kappa.md").write_text(
            "_No judge calibration data yet._\n", encoding="utf-8"
        )
        # Empty-shape SVG so the README embed isn't a broken image.
        (out_dir / "pareto.svg").write_text(_placeholder_pareto_svg(), encoding="utf-8")
        return

    results = load_results_jsonl(results_path)
    summaries = summarize_run(results)
    headline_rows: list[dict[str, object]] = [
        {
            "model_id": s.model_id,
            "metric_name": s.metric_name,
            "mean": s.mean,
            "lo": s.lo,
            "hi": s.hi,
            "n": s.n,
            "method": s.method,
        }
        for s in summaries
        if s.metric_name == metric
    ]
    table_md = _render_headline_table(headline_rows)
    (out_dir / "headline_table.md").write_text(table_md + "\n", encoding="utf-8")
    click.echo(f"wrote {out_dir / 'headline_table.md'} ({len(headline_rows)} rows)")

    pareto_points = cost_quality_points(results, ea_metric=metric)
    if pareto_points:
        plot_pareto(
            [p.model_dump() for p in pareto_points],
            save_path=out_dir / "pareto.svg",
            x_dim="mean_cost_usd",
            y_dim="mean_ea",
            title="Cost / Execution Accuracy Pareto Frontier",
        )
        click.echo(f"wrote {out_dir / 'pareto.svg'}")

    # Judge kappa lives in a separate calibration-set artefact (a
    # regular results JSONL has no human gold labels). We leave the
    # kappa file as a placeholder pointing at run_judge_calibration.py
    # so the README's structure is intact even when only the eval
    # has been run.
    kappa_path = out_dir / "judge_kappa.md"
    if not kappa_path.exists():
        kappa_path.write_text(
            (
                "_Run `uv run python scripts/run_judge_calibration.py` against "
                "your calibration JSONL to populate this section -- judge kappa "
                "requires human gold labels that aren't in the regular results "
                "artefact._\n"
            ),
            encoding="utf-8",
        )
        click.echo(f"wrote placeholder {kappa_path}")


if __name__ == "__main__":
    main()
