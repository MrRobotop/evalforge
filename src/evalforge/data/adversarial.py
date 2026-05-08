"""Adversarial-test loader and contract.

Adversarial examples are hand-curated text-to-SQL questions designed to
expose specific failure modes — schema-name perturbations, ambiguous
quantifiers, implicit joins, NULL semantics, negation, etc. They share
the ``EvalExample`` shape but carry extra structured metadata so error
analysis can be sliced by failure category.

The dataset file is a JSONL produced by the human review pipeline
(``scripts/review_adversarial.py``). Each line is one
``AdversarialExample`` serialized to JSON. Loading is lazy:
``load_adversarial_set(path)`` returns a list; iteration is the caller's
responsibility.

Categories are an open Literal (any string) at the loader boundary so
new categories can be added without a code change. The
``CATEGORIES_DOCUMENTED`` set lists the ones METHODOLOGY.md describes —
a loader warning fires for any unknown category, surfacing drift.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

from pydantic import BaseModel, ConfigDict

CATEGORIES_DOCUMENTED: frozenset[str] = frozenset(
    {
        "schema_perturbation",
        "lexical_trap",
        "ambiguous_quantifier",
        "implicit_join",
        "null_semantics",
        "date_arithmetic",
        "negation",
    }
)


class AdversarialExample(BaseModel):
    """One adversarial text-to-SQL example."""

    id: str
    db_id: str
    question: str
    gold_sql: str
    category: str
    difficulty: str = "hard"
    rationale: str = ""
    db_path: Path | None = None

    model_config = ConfigDict(frozen=True)


def load_adversarial_set(path: Path | str) -> list[AdversarialExample]:
    """Read a JSONL file of adversarial examples; warn on unknown categories.

    Returns the examples in source order. Pydantic enforces the static
    shape; this function adds two pieces of dynamic validation:

    - Unknown ``category`` values trigger a ``UserWarning`` (one per
      category, not per example) so drift between the dataset and
      METHODOLOGY.md surfaces visibly without blocking loads.
    - ``id`` uniqueness is enforced; a duplicate raises ``ValueError``
      because cross-aggregation depends on stable IDs.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"adversarial set not found at {p}. Build it with "
            f"scripts/draft_adversarial.py + scripts/review_adversarial.py."
        )

    examples: list[AdversarialExample] = []
    seen_ids: set[str] = set()
    seen_unknown: set[str] = set()

    for lineno, raw in enumerate(p.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        payload = json.loads(line)
        ex = AdversarialExample.model_validate(payload)
        if ex.id in seen_ids:
            raise ValueError(f"duplicate id {ex.id!r} at {p}:{lineno}")
        seen_ids.add(ex.id)
        if ex.category not in CATEGORIES_DOCUMENTED and ex.category not in seen_unknown:
            seen_unknown.add(ex.category)
            warnings.warn(
                f"adversarial example {ex.id!r} uses undocumented category "
                f"{ex.category!r}; consider updating METHODOLOGY.md",
                stacklevel=2,
            )
        examples.append(ex)

    return examples
