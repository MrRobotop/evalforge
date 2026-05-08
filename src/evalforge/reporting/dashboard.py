"""Streamlit entry point for the evalforge dashboard.

Run with::

    make dashboard
    # or:
    streamlit run src/evalforge/reporting/dashboard.py

The dashboard reads a results JSONL produced by ``evalforge run``.
The path is configured via the ``EVALFORGE_RESULTS_JSONL`` env var
(default ``./results/results.jsonl``); switch runs by re-exporting
the var and refreshing the page.

Pages live in ``src/evalforge/reporting/pages/`` and Streamlit
auto-discovers them via its multipage convention.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st


def get_results_path() -> Path:
    """Resolve the configured results JSONL path.

    Pulled into a function so pages can reuse it and tests can call it
    without booting the Streamlit runtime.
    """
    return Path(os.environ.get("EVALFORGE_RESULTS_JSONL", "./results/results.jsonl"))


def main() -> None:
    """Render the landing page (Streamlit auto-finds sibling pages/ files)."""
    st.set_page_config(page_title="evalforge", layout="wide")
    st.title("evalforge")
    st.markdown(
        """
        A multi-method evaluation harness for text-to-SQL models.

        - **Overview** — per-model headline metrics with confidence
          intervals, method-labelled.
        - **Cost / Quality** — Pareto frontier across models on the
          accuracy / cost / latency plane.
        - **Compare Models** — paired McNemar / paired-bootstrap
          comparisons of two models on the same example set.
        - **Drill Down** — per-example browser with filters by model,
          dataset, and correctness.
        - **Judge Calibration** — kappa, FP/FN rates for each
          configured judge against committed human labels.
        - **Regression Tracker** — diff a candidate run against a
          baseline, surfacing examples that newly failed.
        """
    )

    results_path = get_results_path()
    if not results_path.exists():
        st.warning(
            f"results JSONL not found at `{results_path}`. "
            f"Run `evalforge run --config configs/experiments/baseline.yaml` "
            "first, or set `EVALFORGE_RESULTS_JSONL` to a different path."
        )
    else:
        st.info(f"reading results from `{results_path}`")


if __name__ == "__main__":
    main()
