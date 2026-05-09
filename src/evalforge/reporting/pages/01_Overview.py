"""Overview page — per-model headline metrics with method-labelled CIs.

Layout:

1. **Top row: best-of-class cards.** Headline EA winner, ESM winner,
   cheapest model — with their values. A senior ML engineer reads
   the top of this page in two seconds and walks away with the
   ranking.
2. **Per-(model, metric) table** with the winning row in each metric
   highlighted by a leading 🥇 marker. Sortable; default sort is
   metric → mean desc so the "what's best on EA" answer is the top
   of that metric block.
3. **Small-sample warning banner** when any slice has n below the
   threshold — placed *above* the table so a wide CI isn't mistaken
   for a confident reading.
4. **Glossary expander** explaining the metrics + CI methods so
   jargon (kappa, Wilson, percentile bootstrap) doesn't require
   external context.
"""

from __future__ import annotations

import streamlit as st

from evalforge.reporting._ui import (
    GLOSSARY,
    fmt_accuracy,
    fmt_ci,
    fmt_cost_usd,
    fmt_int,
)
from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import (
    SMALL_N_THRESHOLD,
    cost_quality_points,
    load_results_jsonl,
    summarize_run,
)
from evalforge.runner.result import Result, total_cost_usd


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    return [r.model_dump() for r in load_results_jsonl(path_str)]


def _best_per_metric(rows: list) -> dict[str, str]:
    """Map metric_name → model_id with the best mean for that metric."""
    by_metric: dict[str, list] = {}
    for s in rows:
        by_metric.setdefault(s.metric_name, []).append(s)
    return {
        metric: max(slices, key=lambda s: s.mean).model_id for metric, slices in by_metric.items()
    }


def render() -> None:
    """Render the Overview dashboard page."""
    st.title("Overview")
    path = get_results_path()
    if not path.exists():
        st.error(f"results JSONL not found at `{path}`")
        st.code(
            "evalforge run --config configs/experiments/baseline.yaml --limit 5",
            language="bash",
        )
        return

    raw = _load(str(path))
    results = [Result.model_validate(r) for r in raw]
    if not results:
        st.info("no results in the JSONL")
        return

    summaries = summarize_run(results)
    if not summaries:
        st.info("no scored metrics to summarize")
        return

    best_by_metric = _best_per_metric(summaries)

    # ----- Top: best-of-class cards -----
    st.subheader("Headline winners")
    cols = st.columns(min(4, len(best_by_metric) + 1))
    metric_order = sorted(best_by_metric)
    for i, metric in enumerate(metric_order[:3]):
        winner_id = best_by_metric[metric]
        winner = next(s for s in summaries if s.model_id == winner_id and s.metric_name == metric)
        cols[i].metric(
            f"🥇 best {metric}",
            f"{fmt_accuracy(winner.mean)}",
            help=f"95% CI {fmt_ci(winner.lo, winner.hi)} ({winner.method}, n={winner.n})",
        )

    # Cheapest model card (only if we have cost data).
    cqs = cost_quality_points(results)
    cqs_with_cost = [p for p in cqs if p.mean_cost_usd > 0.0]
    if cqs_with_cost:
        cheapest = min(cqs_with_cost, key=lambda p: p.mean_cost_usd)
        cols[-1].metric(
            "💰 cheapest model",
            cheapest.model_id,
            help=f"mean cost per call: {fmt_cost_usd(cheapest.mean_cost_usd)}",
        )

    # ----- Run summary cards -----
    st.markdown("---")
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("results rows", fmt_int(len(results)))
    sc2.metric("examples", fmt_int(len({r.example_id for r in results})))
    sc3.metric("total cost", fmt_cost_usd(total_cost_usd(results)))

    # ----- Per-(model, metric) table -----
    st.markdown("---")
    st.subheader("Per-model metric summary")
    if any(s.is_small_sample for s in summaries):
        st.warning(
            f"⚠️  Some metric slices have n < {SMALL_N_THRESHOLD}. "
            "CIs are wide; treat differences smaller than the CI width with "
            "skepticism. Wilson-score CI (preferred for small-n binary) is "
            "labelled in the `method` column."
        )

    table = []
    for s in summaries:
        is_winner = best_by_metric.get(s.metric_name) == s.model_id
        table.append(
            {
                "🥇": "🥇" if is_winner else "",
                "model_id": s.model_id,
                "metric": s.metric_name,
                "n": fmt_int(s.n),
                "mean": fmt_accuracy(s.mean),
                "95% CI": fmt_ci(s.lo, s.hi),
                "method": s.method,
                "small_n": "yes" if s.is_small_sample else "",
            }
        )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "🥇": st.column_config.TextColumn("", width="small"),
            "small_n": st.column_config.TextColumn("small_n?", width="small"),
        },
    )

    # ----- Glossary -----
    with st.expander("📚 What do these metrics and CI methods mean?"):
        for key in (
            "execution_accuracy",
            "exact_set_match",
            "component_match",
            "wilson_score",
            "percentile_bootstrap",
        ):
            st.markdown(f"**{key}** — {GLOSSARY[key]}")


render()
