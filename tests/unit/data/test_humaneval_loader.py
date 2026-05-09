"""Tests for the HumanEval dataset loader.

We never hit HuggingFace from the unit suite -- ``$EVALFORGE_HUMANEVAL_PATH``
points the loader at a tiny committed fixture so the tests stay
fast, hermetic, and runnable on contributors without HF auth.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "tiny_humaneval.jsonl"


@pytest.mark.fast
def test_load_humaneval_returns_pydantic_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    from evalforge.data.humaneval import HumanEvalExample, load_humaneval

    monkeypatch.setenv("EVALFORGE_HUMANEVAL_PATH", str(_FIXTURE))
    rows = load_humaneval()
    assert len(rows) == 2
    assert all(isinstance(r, HumanEvalExample) for r in rows)
    # All required fields populated.
    first = rows[0]
    assert first.task_id == "HumanEval/0"
    assert "def add" in first.prompt
    assert "return a + b" in first.canonical_solution
    assert "assert candidate(1, 2) == 3" in first.test
    assert first.entry_point == "add"


@pytest.mark.fast
def test_load_humaneval_sorts_by_task_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sorted output -> deterministic sample selection downstream."""
    from evalforge.data.humaneval import load_humaneval

    monkeypatch.setenv("EVALFORGE_HUMANEVAL_PATH", str(_FIXTURE))
    rows = load_humaneval()
    ids = [r.task_id for r in rows]
    assert ids == sorted(ids)


@pytest.mark.fast
def test_load_humaneval_rejects_duplicate_task_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A duplicate task_id would over-weight some examples in the
    headline mean. Loader must error loudly, not silently de-dup."""
    from evalforge.data.humaneval import load_humaneval

    bad = tmp_path / "dup.jsonl"
    bad.write_text(
        '{"task_id": "HumanEval/0", "prompt": "p", "canonical_solution": "s", '
        '"test": "t", "entry_point": "f"}\n'
        '{"task_id": "HumanEval/0", "prompt": "p2", "canonical_solution": "s2", '
        '"test": "t2", "entry_point": "f"}\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("EVALFORGE_HUMANEVAL_PATH", str(bad))
    with pytest.raises(ValueError) as exc:
        load_humaneval()
    assert "duplicate" in str(exc.value).lower()
    assert "HumanEval/0" in str(exc.value)


@pytest.mark.fast
def test_load_humaneval_rejects_missing_required_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row missing entry_point would crash the metric mid-eval.
    Loader must catch this at load time, not let it propagate."""
    from pydantic import ValidationError

    from evalforge.data.humaneval import load_humaneval

    bad = tmp_path / "missing.jsonl"
    # No entry_point field.
    bad.write_text(
        '{"task_id": "HumanEval/0", "prompt": "p", "canonical_solution": "s", "test": "t"}\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("EVALFORGE_HUMANEVAL_PATH", str(bad))
    with pytest.raises(ValidationError):
        load_humaneval()
