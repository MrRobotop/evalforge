"""Drill Down page — per-example browser with search, filters, and diff view.

UX changes from the first cut:

- **Search box** matches the question text *or* example_id, so you can
  find a specific example without scrolling a 500-row dropdown.
- **Active-filter chips** make it obvious what's filtered.
- **Side-by-side gold/predicted SQL** with a unified-diff view in an
  expander for quick visual scanning.
- **Schema panel** (CREATE TABLE) loaded lazily for the example's db_id
  so the user can see what tables/columns the model had to work with.
- **Result cards** for each metric with color-coded pass/fail.
"""

from __future__ import annotations

import difflib
from pathlib import Path

import streamlit as st

from evalforge.reporting._ui import GLOSSARY, fmt_accuracy
from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import filter_results, load_results_jsonl


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    return [r.model_dump() for r in load_results_jsonl(path_str)]


@st.cache_data(ttl=300)
def _schema_for(db_path_str: str) -> str:
    """Render the schema for ``db_path``. Returns empty string on failure."""
    try:
        from evalforge.data.schema import SchemaIntrospector

        return SchemaIntrospector(Path(db_path_str)).create_table_ddl()
    except Exception:
        return ""


def _unified_diff(gold: str, predicted: str) -> str:
    diff = difflib.unified_diff(
        gold.splitlines(),
        predicted.splitlines(),
        fromfile="gold",
        tofile="predicted",
        lineterm="",
    )
    return "\n".join(diff)


def render() -> None:
    """Render the Drill Down dashboard page."""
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

    # ----- Filters row -----
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        model_id = st.selectbox("Model", ["(all)", *models], index=0)
    with fc2:
        dataset_name = st.selectbox("Dataset", ["(all)", *datasets], index=0)
    with fc3:
        metric_name = st.selectbox(
            "Filter metric",
            ["(none)", *metrics],
            index=0,
            help="If set, the correctness filter applies to this metric.",
        )
    with fc4:
        correctness = st.selectbox("Correctness", ["any", "correct", "wrong"], index=0)

    # ----- Search -----
    search = st.text_input("🔍 Search examples (matches example_id or question text)", value="")

    filtered = filter_results(
        results,
        model_id=None if model_id == "(all)" else model_id,
        dataset_name=None if dataset_name == "(all)" else dataset_name,
        metric_name=None if metric_name == "(none)" else metric_name,
        correctness=correctness,
    )
    if search.strip():
        s = search.strip().lower()
        filtered = [r for r in filtered if s in r.example_id.lower() or s in r.question.lower()]

    # Active-filter chips.
    active = []
    if model_id != "(all)":
        active.append(f"model: `{model_id}`")
    if dataset_name != "(all)":
        active.append(f"dataset: `{dataset_name}`")
    if metric_name != "(none)" and correctness != "any":
        active.append(f"{metric_name} = `{correctness}`")
    if search.strip():
        active.append(f"search: `{search.strip()}`")
    if active:
        st.caption("Active filters: " + " · ".join(active))

    st.caption(f"Showing **{len(filtered)}** of **{len(results)}** results")

    if not filtered:
        st.info("no results match these filters — try clearing some.")
        return

    # ----- Example picker -----
    options = [f"{r.example_id} | {r.model_id}" for r in filtered]
    pick = st.selectbox(
        "Example",
        options,
        index=0,
        help="Selectbox is searchable — start typing to filter.",
    )
    selected = filtered[options.index(pick)]

    # ----- Header -----
    st.markdown("---")
    st.markdown(f"### `{selected.example_id}` — `{selected.model_id}`")
    meta1, meta2, meta3, meta4 = st.columns(4)
    meta1.markdown(f"**dataset**\n{selected.dataset_name}")
    meta2.markdown(f"**db_id**\n{selected.db_id}")
    meta3.markdown(f"**prompt**\n`{selected.prompt_version}`")
    meta4.markdown(f"**cached**\n{'yes' if selected.cached else 'no'}")

    # ----- Question -----
    st.markdown("**Question**")
    st.write(selected.question)

    # ----- Per-metric pass/fail cards -----
    st.markdown("**Metric scores**")
    metric_cols = st.columns(max(1, len(selected.metric_scores)))
    for i, (mname, score) in enumerate(sorted(selected.metric_scores.items())):
        is_binary_pass = score >= 1.0
        emoji = "✅" if is_binary_pass else ("🟡" if score > 0 else "❌")
        metric_cols[i].metric(f"{emoji} {mname}", fmt_accuracy(score))

    # ----- Side-by-side prediction vs gold -----
    # The label and syntax-highlighting language adapt to the dataset --
    # SQL for Spider/BIRD, Python for HumanEval -- so the page works for
    # any domain the harness supports.
    code_lang = "python" if selected.dataset_name == "humaneval" else "sql"
    st.markdown(f"**{code_lang.upper()}**")
    sql_a, sql_b = st.columns(2)
    with sql_a:
        st.markdown("**Gold**")
        st.code(selected.gold, language=code_lang)
    with sql_b:
        st.markdown("**Predicted**")
        st.code(selected.prediction or "(empty — extraction failed)", language=code_lang)

    # ----- Diff view -----
    if selected.prediction and selected.prediction != selected.gold:
        with st.expander("🔍 Unified diff (gold ↔ predicted)"):
            st.code(_unified_diff(selected.gold, selected.prediction), language="diff")

    # ----- Metric details JSON -----
    if selected.metric_details:
        with st.expander("Metric details (per-metric diagnostics)"):
            st.json(selected.metric_details)

    # ----- Judge verdicts -----
    if selected.judge_verdicts:
        with st.expander(f"Judge verdicts ({len(selected.judge_verdicts)})"):
            st.json(selected.judge_verdicts)

    # ----- Schema panel -----
    if hasattr(selected, "db_path") and selected.db_path:
        schema = _schema_for(str(selected.db_path))
        if schema:
            with st.expander("📋 Schema (CREATE TABLE statements)"):
                st.code(schema, language="sql")

    # ----- Raw response -----
    if selected.raw_response and selected.raw_response.strip() != selected.prediction.strip():
        with st.expander("Raw model response (pre-extraction)"):
            st.text(selected.raw_response)

    # ----- Glossary -----
    with st.expander("📚 What do the metric scores mean?"):
        for k in ("execution_accuracy", "exact_set_match", "component_match"):
            st.markdown(f"**{k}** — {GLOSSARY[k]}")


render()
