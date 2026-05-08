"""Compare Models page — paired McNemar / paired-bootstrap of two models."""

from __future__ import annotations

import streamlit as st

from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import compare_models, load_results_jsonl


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    results = load_results_jsonl(path_str)
    return [r.model_dump() for r in results]


def render() -> None:
    st.title("Compare Models")

    path = get_results_path()
    if not path.exists():
        st.error(f"results JSONL not found at `{path}`")
        return

    raw = _load(str(path))
    from evalforge.runner.result import Result

    results = [Result.model_validate(r) for r in raw]
    if not results:
        st.info("no results to compare")
        return

    models = sorted({r.model_id for r in results})
    metrics = sorted({m for r in results for m in r.metric_scores})

    if len(models) < 2:
        st.warning(f"need at least 2 distinct models in the results to compare. Found: {models}")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        model_a = st.selectbox("Model A", models, index=0)
    with col2:
        # Default model B to a different model than A.
        default_b = 1 if len(models) > 1 else 0
        model_b = st.selectbox("Model B", models, index=default_b)
    with col3:
        metric_name = st.selectbox("Metric", metrics, index=0)

    if model_a == model_b:
        st.warning("pick two different models to compare")
        return

    try:
        cmp = compare_models(results, model_a=model_a, model_b=model_b, metric_name=metric_name)
    except ValueError as e:
        st.error(str(e))
        return

    st.subheader(f"Paired comparison: {model_a} vs {model_b} on {metric_name}")
    st.caption(
        f"n_paired = {cmp.n_paired}; "
        f"test = {'McNemar (binary)' if cmp.is_binary else 'paired bootstrap (continuous)'}"
    )

    if cmp.is_binary and cmp.mcnemar is not None:
        m = cmp.mcnemar
        col_a, col_b, col_c = st.columns(3)
        col_a.metric(f"{model_a} correct, {model_b} wrong", m.n_a_correct_b_wrong)
        col_b.metric(f"{model_b} correct, {model_a} wrong", m.n_a_wrong_b_correct)
        col_c.metric("p-value", f"{m.p_value:.4f}")
        if m.p_value < 0.05:
            st.success("models differ significantly on this metric (p<0.05)")
        else:
            st.info(
                "no significant difference detected (p>=0.05). "
                "Either the effect is small or the sample is too small."
            )
    elif cmp.paired_diff is not None:
        d = cmp.paired_diff
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("mean diff (A - B)", f"{d.mean_diff:.4f}")
        col_b.metric("CI lo", f"{d.lo:.4f}")
        col_c.metric("CI hi", f"{d.hi:.4f}")
        if d.lo > 0:
            st.success(f"{model_a} > {model_b} (95% CI excludes 0)")
        elif d.hi < 0:
            st.success(f"{model_b} > {model_a} (95% CI excludes 0)")
        else:
            st.info("CI brackets 0 — no significant difference")

    st.subheader("Examples where the models disagreed")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**{model_a} correct, {model_b} wrong** ({len(cmp.a_only_correct_examples)})")
        st.write(cmp.a_only_correct_examples[:50])
    with col_b:
        st.markdown(f"**{model_b} correct, {model_a} wrong** ({len(cmp.b_only_correct_examples)})")
        st.write(cmp.b_only_correct_examples[:50])


render()
