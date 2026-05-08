"""Tests for the dashboard UI formatting + glossary helpers."""

from __future__ import annotations

import math

import pytest

from evalforge.reporting._ui import (
    GLOSSARY,
    delta_color,
    fmt_accuracy,
    fmt_ci,
    fmt_cost_usd,
    fmt_delta,
    fmt_int,
    fmt_latency_ms,
    fmt_p_value,
    glossary_text,
    kappa_band,
    kappa_color,
)


@pytest.mark.fast
def test_fmt_accuracy_three_decimals() -> None:
    assert fmt_accuracy(0.6118) == "0.612"
    assert fmt_accuracy(1.0) == "1.000"
    assert fmt_accuracy(0.0) == "0.000"


@pytest.mark.fast
def test_fmt_cost_usd_small_uses_four_decimals() -> None:
    assert fmt_cost_usd(0.0023) == "$0.0023"
    assert fmt_cost_usd(0.000_001) == "$0.0000"


@pytest.mark.fast
def test_fmt_cost_usd_large_uses_two_decimals() -> None:
    assert fmt_cost_usd(12.41) == "$12.41"
    assert fmt_cost_usd(1.0) == "$1.00"


@pytest.mark.fast
def test_fmt_cost_usd_none_is_na() -> None:
    assert fmt_cost_usd(None) == "n/a"


@pytest.mark.fast
def test_fmt_latency_ms_one_decimal() -> None:
    assert fmt_latency_ms(234.567) == "234.6 ms"
    assert fmt_latency_ms(0.5) == "0.5 ms"


@pytest.mark.fast
def test_fmt_int_thousands_separator() -> None:
    assert fmt_int(1234) == "1,234"
    assert fmt_int(0) == "0"


@pytest.mark.fast
def test_fmt_delta_signed() -> None:
    assert fmt_delta(0.042) == "+0.042"
    assert fmt_delta(-0.042) == "-0.042"
    assert fmt_delta(0.0) == "+0.000"


@pytest.mark.fast
def test_fmt_p_value_collapses_below_threshold() -> None:
    assert fmt_p_value(0.0001) == "<0.001"
    assert fmt_p_value(0.234) == "0.234"
    assert fmt_p_value(0.5) == "0.500"


@pytest.mark.fast
def test_fmt_ci_renders_with_brackets() -> None:
    assert fmt_ci(0.5, 0.7) == "[0.500, 0.700]"


@pytest.mark.fast
def test_kappa_band_thresholds() -> None:
    assert kappa_band(-0.1) == "poor"
    assert kappa_band(0.39) == "poor"
    assert kappa_band(0.4) == "moderate"
    assert kappa_band(0.59) == "moderate"
    assert kappa_band(0.6) == "strong"
    assert kappa_band(0.79) == "strong"
    assert kappa_band(0.8) == "very_strong"
    assert kappa_band(1.0) == "very_strong"


@pytest.mark.fast
def test_kappa_band_nan_classified_poor() -> None:
    assert kappa_band(math.nan) == "poor"


@pytest.mark.fast
def test_kappa_color_distinct_per_band() -> None:
    colors = {kappa_color(k) for k in [0.1, 0.5, 0.7, 0.9]}
    assert len(colors) == 4


@pytest.mark.fast
def test_delta_color_thresholds() -> None:
    assert delta_color(0.05) == "#2ca02c"  # green
    assert delta_color(-0.05) == "#d62728"  # red
    assert delta_color(0.001) == "#7f7f7f"  # gray (within noise band)
    assert delta_color(0.0) == "#7f7f7f"


@pytest.mark.fast
def test_glossary_has_required_keys() -> None:
    # Every metric / method name surfaced in pages must have a glossary
    # entry so the dashboard never displays jargon without a definition.
    required = {
        "execution_accuracy",
        "exact_set_match",
        "component_match",
        "wilson_score",
        "percentile_bootstrap",
        "mcnemar",
        "paired_bootstrap",
        "kappa",
        "pareto_frontier",
    }
    assert required <= GLOSSARY.keys()


@pytest.mark.fast
def test_glossary_text_falls_back_to_key() -> None:
    assert glossary_text("not_a_real_key") == "not_a_real_key"


@pytest.mark.fast
def test_glossary_entries_are_non_empty() -> None:
    for k, v in GLOSSARY.items():
        assert v.strip(), f"empty glossary entry for {k}"
