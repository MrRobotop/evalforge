"""Regression Tracker page — diff a candidate run against a baseline.

The baseline JSONL location is configurable via
``EVALFORGE_BASELINE_RESULTS_JSONL`` (default
``./results/baseline.jsonl``); the candidate is the same
``EVALFORGE_RESULTS_JSONL`` the rest of the dashboard uses.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from evalforge.reporting.dashboard import get_results_path
from evalforge.reporting.data import load_results_jsonl, regression_diff


def _baseline_path() -> Path:
    return Path(os.environ.get("EVALFORGE_BASELINE_RESULTS_JSONL", "./results/baseline.jsonl"))


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    return [r.model_dump() for r in load_results_jsonl(path_str)]


def render() -> None:
    st.title("Regression Tracker")

    baseline_path = _baseline_path()
    candidate_path = get_results_path()

    if not baseline_path.exists():
        st.warning(
            f"baseline JSONL not found at `{baseline_path}`. Set "
            "`EVALFORGE_BASELINE_RESULTS_JSONL` to a frozen run you want "
            "to diff against."
        )
        return
    if not candidate_path.exists():
        st.error(
            f"candidate (current) JSONL not found at `{candidate_path}`. "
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
    metric_name = st.selectbox("Metric", metrics, index=0)

    deltas = regression_diff(baseline=baseline, candidate=candidate, metric_name=metric_name)
    if not deltas:
        st.info("no shared (model, example) pairs between baseline and candidate — can't diff.")
        return

    st.subheader("Per-model delta")
    table = [
        {
            "model_id": d.model_id,
            "metric": d.metric_name,
            "n_paired": d.n_paired,
            "baseline_mean": round(d.baseline_mean, 4),
            "candidate_mean": round(d.candidate_mean, 4),
            "delta": round(d.delta, 4),
            "newly_failed": len(d.newly_failed_examples),
            "newly_passed": len(d.newly_passed_examples),
        }
        for d in deltas
    ]
    st.dataframe(table, hide_index=True, use_container_width=True)

    for d in deltas:
        if d.newly_failed_examples or d.newly_passed_examples:
            with st.expander(
                f"{d.model_id}: {len(d.newly_failed_examples)} regressions, "
                f"{len(d.newly_passed_examples)} fixes"
            ):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown(f"**Newly failed** ({len(d.newly_failed_examples)})")
                    st.write(d.newly_failed_examples[:50])
                with col_b:
                    st.markdown(f"**Newly passed** ({len(d.newly_passed_examples)})")
                    st.write(d.newly_passed_examples[:50])

    st.caption(
        "Regression = baseline correct AND candidate wrong on the same "
        "(model, example_id, metric). Continuous metrics show only the "
        "mean delta; the failed/passed lists apply to binary metrics."
    )


render()
