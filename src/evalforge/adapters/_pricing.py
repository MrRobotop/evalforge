"""Private pricing lookup and cost computation.

The pricing table is loaded once from ``pricing.yaml`` (sibling file) and
cached for the process lifetime. Cost is computed from token counts and the
table's input/output dollar-per-million-tokens entries. Models with no entry
yield ``None`` and a one-time ``UserWarning`` per model_id.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import yaml

_PRICING_FILE = Path(__file__).parent / "pricing.yaml"
_warned: set[str] = set()


@lru_cache(maxsize=1)
def load_pricing() -> dict[str, dict[str, float]]:
    """Return ``{model_id: {'input': float, 'output': float}}``."""
    raw = yaml.safe_load(_PRICING_FILE.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{_PRICING_FILE} did not parse to a dict")
    return raw


def compute_cost(model_id: str, input_tokens: int, output_tokens: int) -> float | None:
    """Return USD cost or ``None`` if model_id is not priced.

    Emits a one-time ``UserWarning`` per missing model_id.
    """
    pricing = load_pricing()
    entry = pricing.get(model_id)
    if entry is None:
        if model_id not in _warned:
            _warned.add(model_id)
            warnings.warn(
                f"no pricing entry for {model_id!r}; cost_usd will be None. "
                "Update src/evalforge/adapters/pricing.yaml.",
                stacklevel=2,
            )
        return None
    return (input_tokens / 1_000_000) * entry["input"] + (output_tokens / 1_000_000) * entry[
        "output"
    ]


def _reset_warned_for_tests() -> None:
    """Test helper: clear the warn-once state between tests."""
    _warned.clear()
