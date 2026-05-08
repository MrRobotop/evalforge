"""Judge Calibration page — kappa per judge config against committed labels.

Reads a calibration JSONL where each row carries a ``human_label``
and a ``judge_verdicts`` list (one entry per judge config that ran).
The labelled file is produced by Phase 5's ``build_calibration_set.py``
+ ``run_judge_calibration.py``; the location defaults to
``data/calibration/spider_50_with_verdicts.jsonl`` and is overridable
via ``EVALFORGE_CALIBRATION_JSONL``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import streamlit as st

from evalforge.reporting.data import judge_agreement_matrix
from evalforge.reporting.plots import plot_judge_agreement_matrix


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
    st.title("Judge Calibration")
    path = _path()
    rows = _load(str(path))
    if not rows:
        st.warning(
            f"calibration file not found at `{path}`. "
            "Build it with `scripts/build_calibration_set.py` and run "
            "`scripts/run_judge_calibration.py` configured to emit a "
            "JSONL with `human_label` + `judge_verdicts` per row."
        )
        return

    judge_ids, matrix = judge_agreement_matrix(rows)
    if not judge_ids:
        st.info("no non-abstaining judge verdicts in the calibration file")
        return

    st.metric("examples labelled", len(rows))
    st.metric("judge configs", len(judge_ids))

    st.subheader("Cohen's kappa per judge config (vs human)")
    table = [
        {"judge_id": j, "kappa_vs_human": round(k[0], 4)}
        for j, k in zip(judge_ids, matrix, strict=True)
    ]
    st.dataframe(table, hide_index=True, use_container_width=True)

    if len(judge_ids) >= 2:
        st.subheader("Heatmap")
        tmp = Path(
            st.session_state.setdefault(
                "_judge_heatmap_tmp",
                str(Path(tempfile.gettempdir()) / "evalforge_judge_kappa.svg"),
            )
        )
        plot_judge_agreement_matrix(
            matrix,
            row_labels=judge_ids,
            col_labels=["human"],
            save_path=tmp,
        )
        st.image(str(tmp), caption="Kappa: red = poor, green = strong")

    st.caption(
        "Abstaining verdicts (correct=None) are excluded from kappa. "
        "Each judge's effective n equals its non-abstaining count, "
        "shown in the score per row above. Below kappa 0.6 the judge "
        "should not be used for headline decisions."
    )


render()
