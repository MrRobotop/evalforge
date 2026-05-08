"""Overview page — per-model headline metrics with method-labelled CIs."""

from __future__ import annotations

import streamlit as st

from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import (
    SMALL_N_THRESHOLD,
    load_results_jsonl,
    summarize_run,
)
from evalforge.runner.result import total_cost_usd


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    """Cache-friendly loader. Streamlit can hash the str path; not Path."""
    results = load_results_jsonl(path_str)
    return [r.model_dump() for r in results]


def render() -> None:
    st.title("Overview")
    path = get_results_path()
    if not path.exists():
        st.error(f"results JSONL not found at `{path}`")
        return

    raw = _load(str(path))
    from evalforge.runner.result import Result

    results = [Result.model_validate(r) for r in raw]

    st.metric("examples", len(results))
    st.metric("total cost (USD)", f"${total_cost_usd(results):.4f}")

    st.subheader("Per-model metric summary")
    rows = summarize_run(results)
    if not rows:
        st.info("no results to summarize")
        return

    table = [
        {
            "model_id": s.model_id,
            "metric": s.metric_name,
            "n": s.n,
            "mean": round(s.mean, 4),
            "lo": round(s.lo, 4),
            "hi": round(s.hi, 4),
            "method": s.method,
            "small_sample": "yes" if s.is_small_sample else "no",
        }
        for s in rows
    ]
    st.dataframe(table, hide_index=True, use_container_width=True)

    if any(r["small_sample"] == "yes" for r in table):
        st.warning(
            f"some metric slices have n < {SMALL_N_THRESHOLD}; CIs are wide. "
            "Treat single-decimal differences with skepticism."
        )


render()
