"""Compare Models page — paired McNemar / paired-bootstrap of two models.

Layout:

1. **Picker row** with model A, model B, metric.
2. **Side-by-side mean cards** with the delta highlighted.
3. **Verdict banner** (one big colored card): A wins / B wins /
   inconclusive, with the test name and p-value or CI.
4. **2x2 contingency grid** (binary metrics) — far more readable
   than three separate ``st.metric`` cards.
5. **Disagreement examples** in two side-by-side panels.
6. **Glossary** for McNemar / paired bootstrap.
"""

from __future__ import annotations

import streamlit as st

from evalforge.reporting._ui import (
    GLOSSARY,
    fmt_accuracy,
    fmt_ci,
    fmt_delta,
    fmt_p_value,
)
from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import compare_models, load_results_jsonl


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    return [r.model_dump() for r in load_results_jsonl(path_str)]


def _verdict_banner(cmp) -> None:
    """One large banner summarizing the comparison verdict."""
    if cmp.is_binary and cmp.mcnemar is not None:
        m = cmp.mcnemar
        p = m.p_value
        if p < 0.05:
            if m.n_a_correct_b_wrong > m.n_a_wrong_b_correct:
                st.success(
                    f"✅ **{cmp.model_a}** wins on {cmp.metric_name} "
                    f"(McNemar p={fmt_p_value(p)}, "
                    f"+{m.n_a_correct_b_wrong - m.n_a_wrong_b_correct} discordant pairs)"
                )
            else:
                st.success(
                    f"✅ **{cmp.model_b}** wins on {cmp.metric_name} "
                    f"(McNemar p={fmt_p_value(p)}, "
                    f"+{m.n_a_wrong_b_correct - m.n_a_correct_b_wrong} discordant pairs)"
                )
        else:
            st.info(
                f"No significant difference on {cmp.metric_name} "
                f"(McNemar p={fmt_p_value(p)} >= 0.05). "
                "Either the effect is small or n is too small to detect it."
            )
    elif cmp.paired_diff is not None:
        d = cmp.paired_diff
        if d.lo > 0:
            st.success(
                f"✅ **{cmp.model_a}** > **{cmp.model_b}** on {cmp.metric_name} "
                f"(mean delta {fmt_delta(d.mean_diff)}, "
                f"95% CI {fmt_ci(d.lo, d.hi)} excludes 0)"
            )
        elif d.hi < 0:
            st.success(
                f"✅ **{cmp.model_b}** > **{cmp.model_a}** on {cmp.metric_name} "
                f"(mean delta {fmt_delta(d.mean_diff)}, "
                f"95% CI {fmt_ci(d.lo, d.hi)} excludes 0)"
            )
        else:
            st.info(
                f"No significant difference on {cmp.metric_name} "
                f"(mean delta {fmt_delta(d.mean_diff)}, "
                f"95% CI {fmt_ci(d.lo, d.hi)} brackets 0)."
            )


def _contingency_grid(cmp) -> None:
    """2x2 contingency for the binary case (concordant pooled)."""
    m = cmp.mcnemar
    if m is None:
        return
    n_disc = m.n_a_correct_b_wrong + m.n_a_wrong_b_correct
    n_conc = cmp.n_paired - n_disc
    st.markdown("##### 2x2 contingency (paired)")
    grid = [
        {
            "": f"**{cmp.model_a} ✓**",
            f"{cmp.model_b} ✓": f"both ✓ + both ✗ pooled = **{n_conc}**",
            f"{cmp.model_b} ✗": f"**{m.n_a_correct_b_wrong}** ⬅ A wins",
        },
        {
            "": f"**{cmp.model_a} ✗**",
            f"{cmp.model_b} ✓": f"**{m.n_a_wrong_b_correct}** ⬅ B wins",
            f"{cmp.model_b} ✗": "(included in pooled concordant)",
        },
    ]
    st.table(grid)
    st.caption(
        "McNemar reads only the off-diagonal (discordant) cells — the "
        "diagonal cancels because both models did the same thing."
    )


def render() -> None:
    """Render the Compare Models dashboard page."""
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
        st.warning(f"Need at least 2 distinct models in the results to compare. Found: {models}")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        model_a = st.selectbox("Model A", models, index=0)
    with col2:
        b_default = 1 if len(models) > 1 and models[1] != model_a else 0
        model_b = st.selectbox("Model B", models, index=b_default)
    with col3:
        metric_name = st.selectbox("Metric", metrics, index=0)

    if model_a == model_b:
        st.warning("Pick two different models to compare.")
        return

    try:
        cmp = compare_models(results, model_a=model_a, model_b=model_b, metric_name=metric_name)
    except ValueError as e:
        st.error(f"❌ {e}")
        return

    # ----- Side-by-side means -----
    st.markdown("---")
    a_scores = [
        r.metric_scores[metric_name]
        for r in results
        if r.model_id == model_a and metric_name in r.metric_scores
    ]
    b_scores = [
        r.metric_scores[metric_name]
        for r in results
        if r.model_id == model_b and metric_name in r.metric_scores
    ]
    a_mean = sum(a_scores) / len(a_scores) if a_scores else 0.0
    b_mean = sum(b_scores) / len(b_scores) if b_scores else 0.0
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric(model_a, fmt_accuracy(a_mean))
    sc2.metric(model_b, fmt_accuracy(b_mean))
    sc3.metric(f"delta ({model_a} - {model_b})", fmt_delta(a_mean - b_mean))

    st.caption(
        f"Test: **{'McNemar (binary)' if cmp.is_binary else 'paired bootstrap (continuous)'}** · "
        f"n_paired = {cmp.n_paired}"
    )

    # ----- Verdict + (binary) contingency -----
    st.markdown("---")
    _verdict_banner(cmp)
    if cmp.is_binary and cmp.mcnemar is not None:
        _contingency_grid(cmp)

    # ----- Disagreement examples -----
    st.markdown("---")
    st.subheader("Where they disagreed")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**{model_a} ✓ / {model_b} ✗** — {len(cmp.a_only_correct_examples)} examples")
        if cmp.a_only_correct_examples:
            st.code("\n".join(cmp.a_only_correct_examples[:50]), language="text")
        else:
            st.caption("(none)")
    with col_b:
        st.markdown(f"**{model_b} ✓ / {model_a} ✗** — {len(cmp.b_only_correct_examples)} examples")
        if cmp.b_only_correct_examples:
            st.code("\n".join(cmp.b_only_correct_examples[:50]), language="text")
        else:
            st.caption("(none)")

    if len(cmp.a_only_correct_examples) > 50 or len(cmp.b_only_correct_examples) > 50:
        st.caption(
            "Showing first 50 examples per side. "
            "Use the **Drill Down** page to inspect any specific example."
        )

    # ----- Glossary -----
    with st.expander("📚 What test was used and why?"):
        st.markdown(f"**McNemar's test** — {GLOSSARY['mcnemar']}")
        st.markdown(f"**Paired bootstrap** — {GLOSSARY['paired_bootstrap']}")
        st.markdown(
            "**Why paired-or-fail:** comparing two models on the same "
            "examples should always be paired. evalforge raises a clear "
            "error rather than silently dropping examples (which would "
            "tilt the comparison toward whichever arm had the easier "
            "dropped slice)."
        )


render()
