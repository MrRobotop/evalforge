"""Streamlit entry point for the evalforge dashboard.

Run with::

    make dashboard
    # or:
    streamlit run src/evalforge/reporting/dashboard.py

Reads the JSONL artifact produced by ``evalforge run``. Path is
configured via ``EVALFORGE_RESULTS_JSONL`` (default
``./results/results.jsonl``); switch runs by re-exporting and
refreshing.

The landing page is intentionally **a status dashboard** (model count,
example count, total cost, run name, dataset) rather than a wall of
text — a senior ML engineer should be able to load a 4-hour eval and
see the headline scale in under three seconds.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st


def get_results_path() -> Path:
    """Resolve the configured results JSONL path."""
    return Path(os.environ.get("EVALFORGE_RESULTS_JSONL", "./results/results.jsonl"))


def _render_no_results_help(path: Path) -> None:
    st.warning(f"📂 results JSONL not found at `{path}`.")
    st.markdown("**To produce results:**")
    st.code(
        "evalforge run --config configs/experiments/baseline.yaml --limit 5",
        language="bash",
    )
    st.markdown(
        "Or point at a different path:\n"
        "```bash\n"
        "EVALFORGE_RESULTS_JSONL=path/to/your/results.jsonl make dashboard\n"
        "```"
    )


def _render_loaded_summary(results_path: Path) -> None:
    """Quick scale-of-the-run summary cards on the landing page."""
    from evalforge.reporting._ui import fmt_cost_usd, fmt_int
    from evalforge.reporting.data import load_results_jsonl
    from evalforge.runner.result import total_cost_usd

    results = load_results_jsonl(results_path)
    if not results:
        st.info(f"`{results_path}` exists but contains no rows.")
        return

    n_examples = len({r.example_id for r in results})
    n_models = len({r.model_id for r in results})
    datasets = sorted({r.dataset_name for r in results})
    total_cost = total_cost_usd(results)
    cached = sum(1 for r in results if r.cached)
    cached_frac = cached / len(results) if results else 0.0

    st.success(f"📊 Loaded `{results_path}`")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("examples", fmt_int(n_examples))
    c2.metric("models", fmt_int(n_models))
    c3.metric("results rows", fmt_int(len(results)))
    c4.metric("total cost", fmt_cost_usd(total_cost))

    c5, c6 = st.columns(2)
    c5.metric("datasets", ", ".join(datasets) or "—")
    c6.metric("cached fraction", f"{cached_frac:.1%}")

    if cached_frac > 0.5:
        st.caption(
            f"  {cached_frac:.0%} of these rows came from the disk cache "
            "— most of the cost is historical, not from this run."
        )


def main() -> None:
    """Render the landing page."""
    st.set_page_config(page_title="evalforge", layout="wide", page_icon="🧪")
    st.title("🧪 evalforge")
    st.caption(
        "A multi-method evaluation harness for text-to-SQL models. "
        "Use the sidebar to navigate between pages."
    )

    results_path = get_results_path()
    if results_path.exists():
        _render_loaded_summary(results_path)
    else:
        _render_no_results_help(results_path)

    st.markdown("---")
    st.markdown(
        """
        ### Pages
        1. **Overview** — per-model headline metrics with method-labelled
           confidence intervals, best-of-class highlighted.
        2. **Cost / Quality** — Pareto frontier on the accuracy / cost /
           latency plane.
        3. **Compare Models** — paired McNemar / paired-bootstrap
           comparison of two models on the same example set.
        4. **Drill Down** — per-example browser with question / gold /
           predicted side-by-side and metric details.
        5. **Judge Calibration** — Cohen's kappa per judge config
           against committed human labels.
        6. **Regression Tracker** — diff a candidate run against a
           baseline; surfaces newly failed examples.
        """
    )

    with st.expander("🔬 Methodology highlights (click to expand)"):
        st.markdown(
            """
            - **CIs are method-labelled**: Wilson score for binary
              proportions with n < 30; percentile bootstrap otherwise.
              Every CI in the dashboard shows which method produced it.
            - **Comparisons are paired-or-fail**: comparing two models
              requires they scored the same example set. Disjoint sets
              raise an error rather than silently dropping examples.
            - **Cost transparency**: missing-pricing rows are excluded
              from cost means (not zeroed); `cached_fraction` is shown
              so dashboards can split spend into incremental vs. historical.
            - See `METHODOLOGY.md` for the full discipline.
            """
        )


if __name__ == "__main__":
    main()
