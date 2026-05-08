"""Drill Down page — per-example browser with filters."""

from __future__ import annotations

import streamlit as st

from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import filter_results, load_results_jsonl


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    results = load_results_jsonl(path_str)
    return [r.model_dump() for r in results]


def render() -> None:
    st.title("Drill Down")
    path = get_results_path()
    if not path.exists():
        st.error(f"results JSONL not found at `{path}`")
        return

    raw = _load(str(path))
    from evalforge.runner.result import Result

    results = [Result.model_validate(r) for r in raw]
    if not results:
        st.info("no results to display")
        return

    models = sorted({r.model_id for r in results})
    datasets = sorted({r.dataset_name for r in results})
    metrics = sorted({m for r in results for m in r.metric_scores})

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        model_id = st.selectbox("Model", ["(all)", *models], index=0)
    with col2:
        dataset_name = st.selectbox("Dataset", ["(all)", *datasets], index=0)
    with col3:
        metric_name = st.selectbox(
            "Filter metric",
            ["(none)", *metrics],
            index=0,
            help="If set, the correctness filter applies to this metric.",
        )
    with col4:
        correctness = st.selectbox("Correctness", ["any", "correct", "wrong"], index=0)

    filtered = filter_results(
        results,
        model_id=None if model_id == "(all)" else model_id,
        dataset_name=None if dataset_name == "(all)" else dataset_name,
        metric_name=None if metric_name == "(none)" else metric_name,
        correctness=correctness,
    )

    st.caption(f"showing {len(filtered)} of {len(results)} results")

    if not filtered:
        st.info("no results match these filters")
        return

    options = [f"{r.example_id} | {r.model_id}" for r in filtered]
    pick = st.selectbox("Example", options, index=0)
    selected = filtered[options.index(pick)]

    st.markdown(f"### {selected.example_id} — {selected.model_id}")
    st.caption(
        f"dataset={selected.dataset_name} db_id={selected.db_id} "
        f"prompt={selected.prompt_version} cached={selected.cached}"
    )

    st.markdown("**Question**")
    st.write(selected.question)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Gold SQL**")
        st.code(selected.gold_sql, language="sql")
    with col_b:
        st.markdown("**Predicted SQL**")
        st.code(selected.predicted_sql or "(empty)", language="sql")

    st.markdown("**Metric scores**")
    st.json(selected.metric_scores)

    st.markdown("**Metric details**")
    st.json(selected.metric_details)

    if selected.judge_verdicts:
        st.markdown("**Judge verdicts**")
        st.json(selected.judge_verdicts)

    if selected.raw_response and selected.raw_response != selected.predicted_sql:
        with st.expander("Raw model response (pre-extraction)"):
            st.text(selected.raw_response)


render()
