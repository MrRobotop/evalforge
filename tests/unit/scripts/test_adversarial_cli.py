"""Tests for draft_adversarial.py and review_adversarial.py — pure helpers + CLI smoke."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

# ---------- draft_adversarial.py ----------


@pytest.mark.fast
def test_draft_help_runs() -> None:
    from scripts.draft_adversarial import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--db-id" in result.output
    assert "--category" in result.output


@pytest.mark.fast
def test_render_user_prompt_includes_schema_and_category_hint() -> None:
    from scripts.draft_adversarial import render_user_prompt

    out = render_user_prompt(
        db_id="tiny",
        schema_text="CREATE TABLE users (id INTEGER);",
        category="negation",
        n=3,
    )
    assert "tiny" in out
    assert "CREATE TABLE users" in out
    assert "negation" in out
    assert "never" in out.lower()  # category hint mentions negation triggers
    assert "Draft 3" in out


@pytest.mark.fast
def test_render_user_prompt_unknown_category_raises() -> None:
    from scripts.draft_adversarial import render_user_prompt

    with pytest.raises(ValueError, match="unknown category"):
        render_user_prompt(db_id="x", schema_text="", category="not_real", n=1)


@pytest.mark.fast
def test_parse_drafts_strict_json() -> None:
    from scripts.draft_adversarial import parse_drafts

    payload = json.dumps(
        [
            {"question": "q1", "gold_sql": "SELECT 1", "rationale": "r1"},
            {"question": "q2", "gold_sql": "SELECT 2", "rationale": "r2"},
        ]
    )
    drafts = parse_drafts(payload)
    assert len(drafts) == 2
    assert drafts[0]["question"] == "q1"


@pytest.mark.fast
def test_parse_drafts_with_markdown_fences() -> None:
    from scripts.draft_adversarial import parse_drafts

    payload = (
        "```json\n"
        + json.dumps([{"question": "q", "gold_sql": "SELECT 1", "rationale": "r"}])
        + "\n```"
    )
    drafts = parse_drafts(payload)
    assert len(drafts) == 1


@pytest.mark.fast
def test_parse_drafts_with_surrounding_text() -> None:
    from scripts.draft_adversarial import parse_drafts

    payload = (
        "Here are the drafts: "
        + json.dumps([{"question": "q", "gold_sql": "SELECT 1", "rationale": "r"}])
        + " Hope these help."
    )
    drafts = parse_drafts(payload)
    assert len(drafts) == 1


@pytest.mark.fast
def test_parse_drafts_drops_entries_missing_keys() -> None:
    from scripts.draft_adversarial import parse_drafts

    payload = json.dumps(
        [
            {"question": "q", "gold_sql": "SELECT 1", "rationale": "r"},
            {"question": "missing_gold"},
            {"question": "wrong_types", "gold_sql": 42, "rationale": "r"},
        ]
    )
    drafts = parse_drafts(payload)
    assert len(drafts) == 1


@pytest.mark.fast
def test_parse_drafts_returns_empty_on_garbage() -> None:
    from scripts.draft_adversarial import parse_drafts

    assert parse_drafts("not json at all") == []
    assert parse_drafts("{}") == []  # not a list
    assert parse_drafts("null") == []


# ---------- review_adversarial.py ----------


@pytest.mark.fast
def test_review_help_runs() -> None:
    from scripts.review_adversarial import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--out" in result.output


@pytest.mark.fast
def test_materialize_id_format() -> None:
    from scripts.review_adversarial import materialize_id

    assert materialize_id("concert", "negation", 7) == "adv_concert_negation_0007"


@pytest.mark.fast
def test_iter_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    from scripts.review_adversarial import iter_jsonl

    p = tmp_path / "x.jsonl"
    p.write_text("\n" + json.dumps({"a": 1}) + "\n\n" + json.dumps({"b": 2}) + "\n")
    items = list(iter_jsonl(p))
    assert len(items) == 2
    assert items[0]["a"] == 1
    assert items[1]["b"] == 2


@pytest.mark.fast
def test_verify_gold_executes_on_valid_sql_returns_ok() -> None:
    from scripts.review_adversarial import verify_gold_executes

    db = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"
    v = verify_gold_executes(db_path=db, gold_sql="SELECT count(*) FROM users")
    assert v.ok is True
    assert v.error is None
    assert v.row_count == 1
    assert v.elapsed_ms > 0


@pytest.mark.fast
def test_verify_gold_executes_on_broken_sql_reports_error() -> None:
    from scripts.review_adversarial import verify_gold_executes

    db = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"
    v = verify_gold_executes(db_path=db, gold_sql="SLECT broken")
    assert v.ok is False
    assert v.error is not None
    assert v.preview == ()


@pytest.mark.fast
def test_verify_gold_preview_truncated_to_n_rows() -> None:
    from scripts.review_adversarial import verify_gold_executes

    db = Path(__file__).resolve().parents[2] / "fixtures" / "tiny.sqlite"
    v = verify_gold_executes(db_path=db, gold_sql="SELECT id FROM users", preview_rows=2)
    # users table has 3 rows; preview should be capped at 2.
    assert v.row_count == 3
    assert len(v.preview) == 2


@pytest.mark.fast
def test_next_seq_for_handles_empty_or_missing_out_file(tmp_path: Path) -> None:
    from scripts.review_adversarial import _next_seq_for

    missing = tmp_path / "nope.jsonl"
    assert _next_seq_for(missing, "tiny", "negation") == 0

    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert _next_seq_for(empty, "tiny", "negation") == 0


@pytest.mark.fast
def test_next_seq_for_reuses_unused_slots(tmp_path: Path) -> None:
    from scripts.review_adversarial import _next_seq_for

    p = tmp_path / "out.jsonl"
    # Existing entries at seq 0 and 2 → next is 1.
    p.write_text(
        json.dumps({"id": "adv_tiny_negation_0000"})
        + "\n"
        + json.dumps({"id": "adv_tiny_negation_0002"})
        + "\n"
    )
    assert _next_seq_for(p, "tiny", "negation") == 1


@pytest.mark.fast
def test_next_seq_for_appends_at_top_of_dense_run(tmp_path: Path) -> None:
    from scripts.review_adversarial import _next_seq_for

    p = tmp_path / "out.jsonl"
    p.write_text(
        json.dumps({"id": "adv_tiny_negation_0000"})
        + "\n"
        + json.dumps({"id": "adv_tiny_negation_0001"})
        + "\n"
        + json.dumps({"id": "adv_tiny_negation_0002"})
        + "\n"
    )
    assert _next_seq_for(p, "tiny", "negation") == 3


@pytest.mark.fast
def test_next_seq_for_ignores_other_categories_and_dbs(tmp_path: Path) -> None:
    from scripts.review_adversarial import _next_seq_for

    p = tmp_path / "out.jsonl"
    p.write_text(
        json.dumps({"id": "adv_tiny_negation_0000"})
        + "\n"
        + json.dumps({"id": "adv_other_negation_0000"})
        + "\n"
        + json.dumps({"id": "adv_tiny_other_0000"})
        + "\n"
    )
    assert _next_seq_for(p, "tiny", "negation") == 1
    assert _next_seq_for(p, "tiny", "other") == 1
    assert _next_seq_for(p, "other", "negation") == 1
