"""Draft candidate adversarial text-to-SQL examples for one category + db_id.

Uses a Phase-3 ``LiteLLMAdapter`` to ask a strong model to generate
``--n`` candidates targeting a specific failure mode against the schema
of one Spider/BIRD database. The output is a JSONL of *unverified*
candidates; the human review step (``scripts/review_adversarial.py``)
accepts/rejects each and runs the gold SQL against the actual database.

Usage::

    uv run python scripts/draft_adversarial.py \\
        --db-id concert_singer \\
        --category schema_perturbation \\
        --n 5 \\
        --model claude-sonnet-4-6 \\
        --out data/adversarial/_drafts.jsonl

The drafter never writes to ``data/adversarial/spider_adversarial.jsonl``
directly — only the review CLI does, and only for accepted-and-verified
examples. This separation keeps the committed dataset trustworthy.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import click

from evalforge.data.adversarial import CATEGORIES_DOCUMENTED

_DRAFTING_SYSTEM = (
    "You are an SQL expert helping to build an adversarial benchmark "
    "for text-to-SQL models. Your job: write questions that real LLMs "
    "tend to misanswer for a specific reason, paired with the correct "
    "gold SQL. Each candidate must be solvable from the given schema "
    "alone; do not invent tables or columns.\n\n"
    "Output ONLY a JSON array. Each element has these exact keys:\n"
    '  "question": string — natural-language question.\n'
    '  "gold_sql": string — the correct SQL for the given schema.\n'
    '  "rationale": string — one sentence on the failure mode this exercises.\n'
    "No markdown fences, no preamble, no trailing text."
)


_CATEGORY_HINTS: dict[str, str] = {
    "schema_perturbation": (
        "The question should use natural-language phrasing that does NOT "
        "match the schema's identifier exactly. For example, the question "
        "says 'customer' but the schema column is 'user_id'. Force the "
        "model to map natural-language entities to schema names."
    ),
    "lexical_trap": (
        "Include words in the question that LOOK like SQL aggregates, "
        "column names, or keywords (e.g. 'count', 'sum', 'order') but "
        "are being used in their natural-language sense. The trap is "
        "that a naive model uses them as SQL constructs."
    ),
    "ambiguous_quantifier": (
        "Use a vague comparison or ranking word like 'top', 'best', "
        "'most popular', 'biggest' that could be ranked by multiple "
        "columns. Pick one sensible interpretation in the gold SQL and "
        "explain in the rationale which one and why."
    ),
    "implicit_join": (
        "The question must require a JOIN through a table the question "
        "does not name. The gold SQL should perform that join."
    ),
    "null_semantics": (
        "The question should distinguish 'no rows' from 'rows where the "
        "column is NULL'. The gold SQL must use IS NULL / IS NOT NULL "
        "rather than = NULL or != NULL."
    ),
    "date_arithmetic": (
        "The question should require relative date arithmetic ('last "
        "full quarter', 'this year', 'three months ago'). The gold SQL "
        "must compute the date range correctly."
    ),
    "negation": (
        "The question must contain 'never', 'no', 'not', or 'without'. "
        "The gold SQL must use NOT IN / NOT EXISTS / LEFT JOIN+IS NULL "
        "rather than dropping the negation."
    ),
}


def render_user_prompt(*, db_id: str, schema_text: str, category: str, n: int) -> str:
    hint = _CATEGORY_HINTS.get(category)
    if hint is None:
        raise ValueError(f"unknown category {category!r}; choices: {sorted(CATEGORIES_DOCUMENTED)}")
    return (
        f"Database: {db_id}\n\n"
        f"Schema:\n{schema_text}\n\n"
        f"Adversarial category: {category}\n"
        f"What this category exercises:\n{hint}\n\n"
        f"Draft {n} distinct adversarial examples for this category and "
        f"database. Return ONLY a JSON array of {n} objects."
    )


def parse_drafts(response_text: str) -> list[dict[str, str]]:
    """Extract the JSON array from the model's response.

    Tries strict ``json.loads`` first, then a fenced-block extractor,
    then a bracket-greedy fallback. Drops any element missing the
    required keys.
    """
    candidates: list[str] = [response_text.strip()]

    import re

    fence = re.match(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", response_text, re.DOTALL)
    if fence:
        candidates.append(fence.group(1).strip())
    bracket = re.search(r"\[.*\]", response_text, re.DOTALL)
    if bracket:
        candidates.append(bracket.group(0).strip())

    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, list):
            continue
        cleaned: list[dict[str, str]] = []
        for entry in obj:
            if not isinstance(entry, dict):
                continue
            if not all(k in entry for k in ("question", "gold_sql", "rationale")):
                continue
            if not all(isinstance(entry[k], str) for k in ("question", "gold_sql", "rationale")):
                continue
            cleaned.append({k: entry[k] for k in ("question", "gold_sql", "rationale")})
        return cleaned
    return []


async def _draft_one_batch(
    *,
    db_id: str,
    schema_text: str,
    category: str,
    n: int,
    model: str,
) -> list[dict[str, str]]:
    from evalforge.adapters.litellm_adapter import LiteLLMAdapter

    adapter = LiteLLMAdapter(model)
    user = render_user_prompt(db_id=db_id, schema_text=schema_text, category=category, n=n)
    response = await adapter.complete(
        user,
        system=_DRAFTING_SYSTEM,
        temperature=0.3,
        max_tokens=2048,
    )
    return parse_drafts(response.text)


def _resolve_schema_text(db_id: str) -> str:
    from evalforge.data.loaders import load_spider_dev
    from evalforge.data.schema import SchemaIntrospector

    examples = load_spider_dev()
    for ex in examples:
        if ex.db_id == db_id:
            return SchemaIntrospector(ex.db_path).create_table_ddl()
    raise click.ClickException(f"db_id {db_id!r} not found in Spider dev set")


@click.command()
@click.option("--db-id", required=True, help="Spider db_id to target.")
@click.option(
    "--category",
    required=True,
    type=click.Choice(sorted(CATEGORIES_DOCUMENTED)),
    help="Adversarial category to draft.",
)
@click.option("--n", type=int, default=5, help="Number of candidates.")
@click.option(
    "--model",
    default="claude-sonnet-4-6",
    help="Model adapter ID for drafting.",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="JSONL append path for unreviewed candidates.",
)
def cli(db_id: str, category: str, n: int, model: str, out: Path) -> None:
    """Draft N adversarial candidates for one (db_id, category)."""
    schema_text = _resolve_schema_text(db_id)
    drafts = asyncio.run(
        _draft_one_batch(db_id=db_id, schema_text=schema_text, category=category, n=n, model=model)
    )
    if not drafts:
        click.echo("no drafts produced (parse failure?)", err=True)
        sys.exit(1)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for i, d in enumerate(drafts):
            f.write(
                json.dumps(
                    {
                        "id": f"draft_{db_id}_{category}_{i:04d}",
                        "db_id": db_id,
                        "question": d["question"],
                        "gold_sql": d["gold_sql"],
                        "category": category,
                        "rationale": d["rationale"],
                    }
                )
                + "\n"
            )
    click.secho(f"appended {len(drafts)} candidates to {out}", fg="green")


if __name__ == "__main__":
    cli()
