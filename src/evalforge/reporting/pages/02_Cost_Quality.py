"""Cost / Quality page — Pareto frontier plot + sortable model table.

Layout:

1. **Headline cards**: cheapest, most accurate, best cost-per-correct.
2. **Pareto plot** (SVG, cached so it doesn't regenerate every render).
3. **Per-model table** with the frontier members marked. Sortable
   by accuracy desc by default — the "best model" answer.
4. **Glossary** explaining what a Pareto frontier is for non-experts.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from evalforge.reporting._ui import (
    GLOSSARY,
    fmt_accuracy,
    fmt_cost_usd,
    fmt_int,
    fmt_latency_ms,
)
from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import cost_quality_points, load_results_jsonl
from evalforge.reporting.plots import plot_pareto
from evalforge.stats.pareto import pareto_frontier


@st.cache_data(ttl=60)
def _points_for(path_str: str) -> list[dict]:
    results = load_results_jsonl(path_str)
    return [p.model_dump() for p in cost_quality_points(results)]


@st.cache_data(ttl=60)
def _render_pareto_svg(points_payload: list[dict], out_path: str) -> str:
    """Cache-keyed on the points payload — regenerates only when data changes."""
    plot_pareto(points_payload, save_path=out_path)
    return out_path


def render() -> None:
    """Render the Cost Quality dashboard page."""
    st.title("Cost / Quality")
    path = get_results_path()
    if not path.exists():
        st.error(f"results JSONL not found at `{path}`")
        return

    raw = _points_for(str(path))
    if not raw:
        st.info("no results to plot")
        return

    pareto_input = [
        {
            "model_id": p["model_id"],
            "cost_usd": p["mean_cost_usd"],
            "execution_accuracy": p["mean_ea"],
        }
        for p in raw
    ]
    front_models = {
        p["model_id"]
        for p in pareto_frontier(
            pareto_input,
            dimensions=("cost_usd", "execution_accuracy"),
            lower_is_better=(True, False),
        )
    }

    # ----- Headline cards -----
    most_accurate = max(raw, key=lambda p: p["mean_ea"])
    paid = [p for p in raw if p["mean_cost_usd"] > 0]
    cheapest = min(paid, key=lambda p: p["mean_cost_usd"]) if paid else None
    best_cpc = (
        min(paid, key=lambda p: p["mean_cost_usd"] / max(p["mean_ea"], 1e-9)) if paid else None
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "🥇 most accurate",
        most_accurate["model_id"],
        help=f"EA={fmt_accuracy(most_accurate['mean_ea'])}",
    )
    if cheapest is not None:
        c2.metric(
            "💰 cheapest",
            cheapest["model_id"],
            help=f"per-call {fmt_cost_usd(cheapest['mean_cost_usd'])}",
        )
    if best_cpc is not None:
        cpc = best_cpc["mean_cost_usd"] / max(best_cpc["mean_ea"], 1e-9)
        c3.metric(
            "🎯 best cost-per-correct",
            best_cpc["model_id"],
            help=f"cost / EA = {fmt_cost_usd(cpc)} per unit accuracy",
        )

    # ----- Pareto plot (cached SVG) -----
    st.markdown("---")
    st.subheader("Pareto frontier")
    tmp = Path(
        st.session_state.setdefault(
            "_pareto_tmp",
            str(Path(tempfile.gettempdir()) / "evalforge_pareto.svg"),
        )
    )
    svg_path = _render_pareto_svg(pareto_input, str(tmp))
    st.image(
        svg_path,
        caption="Cost (USD, lower=better) vs. Execution Accuracy (higher=better)",
    )

    # ----- Per-model table -----
    st.subheader("Per-model summary")
    table = []
    for p in sorted(raw, key=lambda r: -r["mean_ea"]):
        on_front = p["model_id"] in front_models
        table.append(
            {
                "🏁": "🏁" if on_front else "",
                "model_id": p["model_id"],
                "n": fmt_int(p["n"]),
                "mean_ea": fmt_accuracy(p["mean_ea"]),
                "mean_cost_usd": fmt_cost_usd(p["mean_cost_usd"]),
                "mean_latency_ms": fmt_latency_ms(p["mean_latency_ms"]),
            }
        )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "🏁": st.column_config.TextColumn("", width="small", help="On Pareto frontier"),
        },
    )

    # ----- Glossary -----
    with st.expander("📚 What is a Pareto frontier?"):
        st.markdown(GLOSSARY["pareto_frontier"])
        st.markdown(
            "**Reading the plot:** points on the dashed line are the "
            "*rational picks* — every other model is paying more for less. "
            "If your latency requirement matters, sort the table by latency "
            "and pick the first frontier member that fits."
        )


render()
