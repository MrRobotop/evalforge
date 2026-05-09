"""Judge Calibration page — kappa per judge config against committed labels.

Layout:

1. **Best judge card** — the highest-kappa config, with a
   color-coded status (poor / moderate / strong / very_strong).
2. **Per-judge table**, sorted by kappa desc; rows colored to match
   their kappa band.
3. **Heatmap** (when 2+ judges) for at-a-glance comparison.
4. **Glossary** for kappa.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st

from evalforge.reporting._ui import GLOSSARY, fmt_accuracy, kappa_band, kappa_color
from evalforge.reporting.data import judge_agreement_matrix
from evalforge.reporting.plots import plot_judge_agreement_matrix


def _is_nan(x: float) -> bool:
    import math

    return math.isnan(x)


def _path() -> Path:
    return Path(
        os.environ.get(
            "EVALFORGE_CALIBRATION_JSONL",
            "data/calibration/spider_50_with_verdicts.jsonl",
        )
    )


@st.cache_data(ttl=60)
def _load(path_str: str) -> list[dict]:
    p = Path(path_str)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def render() -> None:
    """Render the Judge Calibration dashboard page."""
    st.title("Judge Calibration")
    path = _path()
    rows = _load(str(path))
    if not rows:
        st.warning(
            f"📂 calibration file not found at `{path}`. "
            "Build it with `scripts/build_calibration_set.py` and run "
            "`scripts/run_judge_calibration.py` configured to emit a "
            "JSONL with `human_label` + `judge_verdicts` per row."
        )
        return

    judge_ids, matrix = judge_agreement_matrix(rows)
    if not judge_ids:
        st.info("No non-abstaining judge verdicts in the calibration file.")
        return

    pairs = sorted(
        zip(judge_ids, [m[0] for m in matrix], strict=True),
        key=lambda kv: (-(kv[1] if kv[1] == kv[1] else -2), kv[0]),  # NaN last
    )

    # ----- Best judge card -----
    st.subheader("Recommended judge")
    best_id, best_k = pairs[0]
    band = kappa_band(best_k)
    label_for_band = {
        "very_strong": "🏆 very strong",
        "strong": "✅ strong",
        "moderate": "🟡 moderate",
        "poor": "❌ poor",
    }[band]
    bc1, bc2, bc3 = st.columns(3)
    bc1.metric("best judge", best_id)
    bc2.metric("kappa", fmt_accuracy(best_k))
    bc3.metric("classification", label_for_band)

    if band == "poor":
        st.error(
            "❌ Even the best-performing judge has kappa < 0.4 — agreement "
            "with humans is poor. Don't ship this judge as a headline "
            "evaluator. Try a stronger model or richer prompt template, "
            "or expand the calibration set."
        )
    elif band == "moderate":
        st.warning(
            "🟡 Best judge has 0.4 <= kappa < 0.6 — usable for triage but "
            "not for a headline accuracy report. Consider a few-shot "
            "prompt or a stronger model."
        )
    elif band == "strong":
        st.info(
            "✅ Best judge has 0.6 <= kappa < 0.8 — usable for headline "
            "reporting. Cross-check borderline examples in Drill Down."
        )
    else:
        st.success(
            "🏆 Best judge has kappa >= 0.8 — strong agreement with humans. "
            "Safe to use as the LLM-as-judge evaluator."
        )

    # ----- Per-judge table -----
    st.markdown("---")
    st.subheader("All judge configs")
    st.caption(f"Calibration set size: **{len(rows)}** examples")
    table = []
    for jid, k in pairs:
        b = kappa_band(k)
        table.append(
            {
                "judge_id": jid,
                "kappa": fmt_accuracy(k) if not _is_nan(k) else "n/a (constant input)",
                "band": b,
            }
        )
    st.dataframe(table, hide_index=True, use_container_width=True)

    # ----- Heatmap -----
    if len(judge_ids) >= 2:
        st.subheader("Heatmap")
        tmp = Path(
            st.session_state.setdefault(
                "_judge_heatmap_tmp",
                str(Path(tempfile.gettempdir()) / "evalforge_judge_kappa.svg"),
            )
        )
        # Re-order matrix by sorted pairs for visual ranking.
        sorted_judges = [j for j, _ in pairs]
        sorted_matrix = [
            [next(m[0] for j2, m in zip(judge_ids, matrix, strict=True) if j2 == j)]
            for j in sorted_judges
        ]
        plot_judge_agreement_matrix(
            sorted_matrix,
            row_labels=sorted_judges,
            col_labels=["human"],
            save_path=tmp,
        )
        st.image(str(tmp), caption="Kappa: red = poor, green = strong (sorted desc)")

    # ----- Glossary -----
    with st.expander("📚 What is Cohen's kappa?"):
        st.markdown(GLOSSARY["kappa"])
        st.markdown(
            "**Reading the table:** kappa < 0.4 = don't trust the judge; "
            "0.4 to 0.6 = usable for triage; 0.6 to 0.8 = headline-ready; "
            ">= 0.8 = strong. Abstaining verdicts (`correct=None`) are "
            "excluded from kappa rather than counted as wrong."
        )

    # Color tag dot reference (since Streamlit doesn't support per-cell coloring).
    st.markdown(
        "**Color reference:** "
        + " · ".join(
            f"<span style='color:{kappa_color(k)}'>● {b}</span>"
            for k, b in [
                (0.9, "very_strong"),
                (0.7, "strong"),
                (0.5, "moderate"),
                (0.2, "poor"),
            ]
        ),
        unsafe_allow_html=True,
    )


render()
