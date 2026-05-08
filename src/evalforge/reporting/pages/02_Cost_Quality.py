"""Cost / Quality page — Pareto frontier plot + sortable model table."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import cost_quality_points, load_results_jsonl
from evalforge.reporting.plots import plot_pareto


@st.cache_data(ttl=60)
def _points_for(path_str: str) -> list[dict]:
    results = load_results_jsonl(path_str)
    return [p.model_dump() for p in cost_quality_points(results)]


def render() -> None:
    st.title("Cost / Quality")
    path = get_results_path()
    if not path.exists():
        st.error(f"results JSONL not found at `{path}`")
        return

    raw = _points_for(str(path))
    if not raw:
        st.info("no results to plot")
        return

    # Adapt our model_id/mean_ea/mean_cost_usd shape to plot_pareto's
    # expected (cost_usd, execution_accuracy) field names.
    pareto_input = [
        {
            "model_id": p["model_id"],
            "cost_usd": p["mean_cost_usd"],
            "execution_accuracy": p["mean_ea"],
        }
        for p in raw
    ]

    # Render the SVG to a session-scoped temp path then display inline.
    tmp = Path(
        st.session_state.setdefault(
            "_pareto_tmp",
            str(Path(tempfile.gettempdir()) / "evalforge_pareto.svg"),
        )
    )
    plot_pareto(pareto_input, save_path=tmp)
    st.image(str(tmp), caption="Cost (USD) vs. Execution Accuracy")

    st.subheader("Per-model summary")
    table = [
        {
            "model_id": p["model_id"],
            "n": p["n"],
            "mean_ea": round(p["mean_ea"], 4),
            "mean_cost_usd": round(p["mean_cost_usd"], 6),
            "mean_latency_ms": round(p["mean_latency_ms"], 1),
        }
        for p in raw
    ]
    st.dataframe(table, hide_index=True, use_container_width=True)

    st.caption(
        "Pareto frontier: connecting line shows non-dominated models. "
        "A model is dominated iff another is at-least-as-cheap AND "
        "at-least-as-accurate, with strict improvement on at least one. "
        "Cost is mean per-call USD; pricing-missing rows are excluded."
    )


render()
