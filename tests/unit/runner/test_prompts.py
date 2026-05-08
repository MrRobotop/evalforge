"""Tests for generation prompts and SQL extraction."""

from __future__ import annotations

import pytest

from evalforge.runner.prompts import (
    ALL_GENERATION_PROMPTS,
    GENERATION_V1,
    GenerationPrompt,
    extract_sql,
)


@pytest.mark.fast
def test_render_substitutes_schema_and_question() -> None:
    out = GENERATION_V1.render(schema_text="CREATE TABLE x (id INTEGER);", question="how many?")
    assert "CREATE TABLE x" in out
    assert "how many?" in out
    assert "SQL:" in out


@pytest.mark.fast
def test_render_omitted_schema_uses_placeholder() -> None:
    out = GENERATION_V1.render(schema_text="", question="q")
    assert "(schema omitted)" in out


@pytest.mark.fast
def test_generation_prompt_is_frozen() -> None:
    from dataclasses import FrozenInstanceError

    p = GenerationPrompt(version="x.v1", system="s", user_template="u")
    with pytest.raises(FrozenInstanceError):
        p.system = "y"  # type: ignore[misc]


@pytest.mark.fast
def test_all_prompts_registered() -> None:
    assert "generation.v1" in ALL_GENERATION_PROMPTS
    assert ALL_GENERATION_PROMPTS["generation.v1"] is GENERATION_V1


@pytest.mark.fast
def test_system_message_forbids_fences_and_preamble() -> None:
    # Defensive: we strip fences anyway, but the prompt itself should ask
    # for clean output so cache keys aren't bloated by markdown.
    sys = GENERATION_V1.system
    assert "no markdown" in sys.lower()
    assert "no preamble" in sys.lower()


# ---------- extract_sql ----------


@pytest.mark.fast
def test_extract_sql_clean_response_passes_through() -> None:
    assert extract_sql("SELECT count(*) FROM users") == "SELECT count(*) FROM users"


@pytest.mark.fast
def test_extract_sql_strips_trailing_semicolon() -> None:
    assert extract_sql("SELECT 1;") == "SELECT 1"


@pytest.mark.fast
def test_extract_sql_strips_markdown_fences() -> None:
    response = "```sql\nSELECT name FROM users\n```"
    assert extract_sql(response) == "SELECT name FROM users"


@pytest.mark.fast
def test_extract_sql_strips_unmarked_fences() -> None:
    response = "```\nSELECT 1\n```"
    assert extract_sql(response) == "SELECT 1"


@pytest.mark.fast
def test_extract_sql_strips_here_is_preamble() -> None:
    response = "Here's the SQL:\nSELECT 1"
    assert extract_sql(response) == "SELECT 1"


@pytest.mark.fast
def test_extract_sql_strips_query_label_preamble() -> None:
    response = "Query:\nSELECT name FROM users WHERE age > 30"
    assert extract_sql(response) == "SELECT name FROM users WHERE age > 30"


@pytest.mark.fast
def test_extract_sql_drops_trailing_explanation_after_blank_line() -> None:
    response = "SELECT count(*) FROM users\n\nThis counts the users."
    assert extract_sql(response) == "SELECT count(*) FROM users"


@pytest.mark.fast
def test_extract_sql_handles_fence_with_explanation_after() -> None:
    response = "Sure!\n```sql\nSELECT 1\n```\nThat returns the constant 1."
    assert extract_sql(response) == "SELECT 1"


@pytest.mark.fast
def test_extract_sql_empty_or_whitespace_returns_empty() -> None:
    assert extract_sql("") == ""
    assert extract_sql("   \n  \t") == ""


@pytest.mark.fast
def test_extract_sql_preserves_internal_whitespace() -> None:
    # Don't collapse spaces inside the SQL — Phase-1 comparator handles
    # whitespace differences itself.
    response = "  SELECT  count(*)  FROM  users  "
    assert extract_sql(response) == "SELECT  count(*)  FROM  users"
