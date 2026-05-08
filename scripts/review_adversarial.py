"""Interactive review of drafted adversarial candidates.

Reads a JSONL of unreviewed candidates (produced by
``draft_adversarial.py``); for each one:

1. Resolves the candidate's db_id to its on-disk SQLite via the Spider
   loader.
2. Executes the candidate's ``gold_sql`` against that database via the
   Phase-1 sandbox. **Auto-rejects** on execution failure (timeout,
   syntax error, missing table). The rationale logged is the executor
   error, never silenced.
3. For candidates whose gold_sql executes, presents the question, gold
   SQL, rationale, and a brief result preview, and asks the human y/n.
4. Accepted candidates are appended to the committed dataset
   (``data/adversarial/spider_adversarial.jsonl``) with a stable ID
   ``adv_<db_id>_<category>_<seq:04d>``. Rejected candidates and their
   rejection reasons are appended to a sibling ``_rejected.jsonl`` for
   audit.

Usage::

    uv run python scripts/review_adversarial.py \\
        data/adversarial/_drafts.jsonl \\
        --out data/adversarial/spider_adversarial.jsonl
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import click


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    error: str | None
    row_count: int
    elapsed_ms: float
    preview: tuple[tuple[object, ...], ...]


def verify_gold_executes(
    *, db_path: str | Path, gold_sql: str, timeout_s: float = 5.0, preview_rows: int = 3
) -> VerifyResult:
    """Run the gold SQL and capture a pass/fail + a small preview.

    Pure wrapper over Phase-1 ``execute`` that returns a structured
    result (no I/O, easy to test in isolation).
    """
    from evalforge.execution import execute

    result = execute(db_path, gold_sql, timeout_s=timeout_s)
    return VerifyResult(
        ok=result.error is None,
        error=result.error,
        row_count=result.row_count,
        elapsed_ms=result.elapsed_ms,
        preview=result.rows[:preview_rows],
    )


def materialize_id(db_id: str, category: str, seq: int) -> str:
    """``adv_<db_id>_<category>_<seq:04d>`` — stable across re-imports."""
    return f"adv_{db_id}_{category}_{seq:04d}"


def iter_jsonl(path: Path) -> Iterator[dict[str, object]]:
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        yield json.loads(line)


def _next_seq_for(out_path: Path, db_id: str, category: str) -> int:
    """Find the smallest unused seq for ``(db_id, category)`` in ``out_path``."""
    if not out_path.exists():
        return 0
    used: set[int] = set()
    prefix = f"adv_{db_id}_{category}_"
    for entry in iter_jsonl(out_path):
        eid = str(entry.get("id", ""))
        if eid.startswith(prefix):
            try:
                used.add(int(eid[len(prefix) :]))
            except ValueError:
                continue
    seq = 0
    while seq in used:
        seq += 1
    return seq


def _resolve_db_path(db_id: str) -> Path:
    from evalforge.data.loaders import load_spider_dev

    for ex in load_spider_dev():
        if ex.db_id == db_id:
            return ex.db_path
    raise click.ClickException(f"db_id {db_id!r} not found in Spider dev set")


def _show_preview(preview: tuple[tuple[object, ...], ...]) -> str:
    if not preview:
        return "(empty result)"
    rows = " | ".join(repr(r) for r in preview)
    return rows


def _prompt_accept(candidate: dict[str, object], verify: VerifyResult) -> bool | None:
    click.echo()
    click.secho("=== Candidate ===", fg="cyan", bold=True)
    click.echo(f"db_id: {candidate['db_id']}")
    click.echo(f"category: {candidate['category']}")
    click.echo(f"question: {candidate['question']}")
    click.secho("gold_sql:", fg="yellow")
    click.echo(f"  {candidate['gold_sql']}")
    click.echo(f"rationale: {candidate.get('rationale', '')}")
    click.echo(
        f"verify: rows={verify.row_count}, elapsed={verify.elapsed_ms:.1f}ms, "
        f"preview={_show_preview(verify.preview)}"
    )
    while True:
        ans = click.prompt("Accept? [y/n/q=quit]", type=str, default="").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        if ans in ("q", "quit"):
            return None
        click.echo("  please type y, n, or q")


@click.command()
@click.argument(
    "drafts_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/adversarial/spider_adversarial.jsonl"),
    help="Append accepted examples here.",
)
@click.option(
    "--rejected",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("data/adversarial/_rejected.jsonl"),
    help="Append rejected candidates + reasons here.",
)
@click.option("--timeout-s", type=float, default=5.0)
def cli(drafts_path: Path, out: Path, rejected: Path, timeout_s: float) -> None:
    """Review drafted adversarial candidates; verify-then-accept."""
    out.parent.mkdir(parents=True, exist_ok=True)
    rejected.parent.mkdir(parents=True, exist_ok=True)

    candidates = list(iter_jsonl(drafts_path))
    if not candidates:
        click.echo("no candidates to review", err=True)
        sys.exit(1)

    accepted_count = 0
    rejected_count = 0
    auto_rejected_count = 0

    with out.open("a") as out_f, rejected.open("a") as rej_f:
        for cand in candidates:
            db_id = str(cand["db_id"])
            category = str(cand["category"])
            try:
                db_path = _resolve_db_path(db_id)
            except click.ClickException as e:
                rej_f.write(json.dumps({**cand, "rejection_reason": str(e)}) + "\n")
                auto_rejected_count += 1
                continue

            verify = verify_gold_executes(
                db_path=db_path, gold_sql=str(cand["gold_sql"]), timeout_s=timeout_s
            )
            if not verify.ok:
                click.secho(
                    f"auto-reject {cand.get('id', '?')}: gold_sql failed: {verify.error}",
                    fg="red",
                )
                rej_f.write(
                    json.dumps({**cand, "rejection_reason": f"gold_sql_error: {verify.error}"})
                    + "\n"
                )
                auto_rejected_count += 1
                continue

            decision = _prompt_accept(cand, verify)
            if decision is None:
                click.echo("quit; not writing remaining candidates.")
                break
            if not decision:
                rej_f.write(json.dumps({**cand, "rejection_reason": "human_reject"}) + "\n")
                rejected_count += 1
                continue

            seq = _next_seq_for(out, db_id, category)
            new_id = materialize_id(db_id, category, seq)
            entry = {
                "id": new_id,
                "db_id": db_id,
                "question": cand["question"],
                "gold_sql": cand["gold_sql"],
                "category": category,
                "rationale": cand.get("rationale", ""),
                "difficulty": cand.get("difficulty", "hard"),
            }
            out_f.write(json.dumps(entry) + "\n")
            out_f.flush()  # so subsequent _next_seq_for sees the new entry
            accepted_count += 1

    click.secho(
        f"\nDone. accepted={accepted_count}, "
        f"human-rejected={rejected_count}, "
        f"auto-rejected={auto_rejected_count}",
        fg="green",
    )


if __name__ == "__main__":
    cli()
