"""Regression Tracker page — diff a candidate run against a baseline.

Layout:

1. **Total-mover headline cards**: total regressions vs total fixes
   across all (model, metric) slices. The most important number a
   release engineer needs to see in 2 seconds.
2. **Per-(model, metric) delta table**, sorted by abs(delta) desc so
   the biggest movers are at the top. Delta column color-coded.
3. **Per-model drill-downs** in expanders, listing newly-failed and
   newly-passed example IDs.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from evalforge.reporting._ui import (
    delta_color,
    fmt_accuracy,
    fmt_delta,
    fmt_int,
)
from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import load_results_jsonl, regression_diff


def _baseline_path() -> Path:
    return Path(os.environ.get("EVALFORGE_BASELINE_RESULTS_JSONL", "./results/baseline.jsonl"))


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    return [r.model_dump() for r in load_results_jsonl(path_str)]


def render() -> None:
    """Render the Regression Tracker dashboard page."""
    st.title("Regression Tracker")

    baseline_path = _baseline_path()
    candidate_path = get_results_path()

    if not baseline_path.exists():
        st.warning(
            f"📂 baseline JSONL not found at `{baseline_path}`. "
            "Set `EVALFORGE_BASELINE_RESULTS_JSONL` to a frozen run "
            "(e.g. last main commit's results)."
        )
        return
    if not candidate_path.exists():
        st.error(
            f"❌ candidate (current) JSONL not found at `{candidate_path}`. "
            "Run `evalforge run ...` first."
        )
        return

    from evalforge.runner.result import Result

    baseline = [Result.model_validate(r) for r in _load(str(baseline_path))]
    candidate = [Result.model_validate(r) for r in _load(str(candidate_path))]
    if not baseline or not candidate:
        st.info("baseline or candidate JSONL is empty")
        return

    metrics = sorted(
        {m for r in candidate for m in r.metric_scores}
        & {m for r in baseline for m in r.metric_scores}
    )
    if not metrics:
        st.info("no metrics in common between baseline and candidate")
        return

    st.caption(
        f"📊 baseline: `{baseline_path}` ({fmt_int(len(baseline))} rows) · "
        f"candidate: `{candidate_path}` ({fmt_int(len(candidate))} rows)"
    )

    metric_name = st.selectbox("Metric", metrics, index=0)

    deltas = regression_diff(baseline=baseline, candidate=candidate, metric_name=metric_name)
    if not deltas:
        st.info(
            "No shared (model, example) pairs between baseline and "
            "candidate — can't diff. Make sure both runs covered the "
            "same examples for at least one model."
        )
        return

    # ----- Total-mover headline -----
    total_failed = sum(len(d.newly_failed_examples) for d in deltas)
    total_passed = sum(len(d.newly_passed_examples) for d in deltas)
    net = total_passed - total_failed

    h1, h2, h3 = st.columns(3)
    h1.metric("🔴 newly failed", fmt_int(total_failed))
    h2.metric("🟢 newly passed", fmt_int(total_passed))
    h3.metric(
        "net change",
        f"{net:+d}",
        delta=net,
        help="newly_passed - newly_failed (binary metrics only)",
    )

    if total_failed > 0 and net < 0:
        st.error(
            f"❌ **Regression**: candidate run has {total_failed} new failures "
            f"and {total_passed} new passes (net {net:+d})."
        )
    elif total_passed > 0 and net > 0:
        st.success(
            f"✅ **Improvement**: candidate run has {total_passed} new passes "
            f"and {total_failed} new failures (net {net:+d})."
        )
    elif total_failed == 0 and total_passed == 0:
        st.info("⚖️  No binary pass/fail changes detected on this metric.")
    else:
        st.info(
            f"⚖️  Even trade: {total_passed} new passes, {total_failed} new "
            f"failures. Inspect the table for *which* models moved."
        )

    # ----- Delta table sorted by abs(delta) desc -----
    st.markdown("---")
    st.subheader("Per-model delta")
    table = []
    for d in sorted(deltas, key=lambda x: -abs(x.delta)):
        table.append(
            {
                "model_id": d.model_id,
                "metric": d.metric_name,
                "n_paired": fmt_int(d.n_paired),
                "baseline_mean": fmt_accuracy(d.baseline_mean),
                "candidate_mean": fmt_accuracy(d.candidate_mean),
                "delta": fmt_delta(d.delta),
                "newly_failed": fmt_int(len(d.newly_failed_examples)),
                "newly_passed": fmt_int(len(d.newly_passed_examples)),
            }
        )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "delta": st.column_config.TextColumn(
                "delta", help="candidate - baseline. Sign = direction."
            ),
        },
    )

    # Color-coded legend below the table since Streamlit dataframes
    # don't expose per-cell color natively.
    st.markdown(
        "**Color reference:** "
        f"<span style='color:{delta_color(0.05)}'>● improvement</span> · "
        f"<span style='color:{delta_color(-0.05)}'>● regression</span> · "
        f"<span style='color:{delta_color(0.001)}'>● within noise band</span>",
        unsafe_allow_html=True,
    )

    # ----- Per-model expanders -----
    st.markdown("---")
    st.subheader("Newly failed / passed examples")
    for d in sorted(deltas, key=lambda x: -len(x.newly_failed_examples)):
        if not d.newly_failed_examples and not d.newly_passed_examples:
            continue
        title = (
            f"{d.model_id}: 🔴 {len(d.newly_failed_examples)} regressions, "
            f"🟢 {len(d.newly_passed_examples)} fixes"
        )
        with st.expander(title):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**🔴 Newly failed** ({len(d.newly_failed_examples)})")
                if d.newly_failed_examples:
                    st.code("\n".join(d.newly_failed_examples[:50]), language="text")
                else:
                    st.caption("(none)")
            with col_b:
                st.markdown(f"**🟢 Newly passed** ({len(d.newly_passed_examples)})")
                if d.newly_passed_examples:
                    st.code("\n".join(d.newly_passed_examples[:50]), language="text")
                else:
                    st.caption("(none)")

    st.caption(
        "**Regression** = baseline correct AND candidate wrong on the same "
        "(model, example_id, metric). Continuous metrics show only the "
        "mean delta; failed/passed lists apply to binary metrics."
    )


render()
