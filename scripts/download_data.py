"""Fetch Spider and BIRD dev sets into ``$EVALFORGE_DATA_ROOT``.

Usage:
    uv run python scripts/download_data.py spider [--data-root PATH]
    uv run python scripts/download_data.py bird   [--data-root PATH]

Spider is fetched from HuggingFace (``xlangai/spider``); on auth errors the
script prints precise login instructions and exits non-zero. BIRD is
distributed as a direct ZIP from https://bird-bench.github.io/ and is not
auto-downloaded — the ``bird`` subcommand prints instructions and exits
non-zero so the user can install it manually. Both subcommands are
idempotent: re-running after a successful install prints
``already present`` and exits 0.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click

_SPIDER_REPO_CANDIDATES = ["premai-io/spider"]
_GATED_INSTRUCTIONS = (
    "Spider is gated on HuggingFace.\n"
    "  1. Visit https://huggingface.co/datasets/premai-io/spider and accept the terms.\n"
    "  2. Run `huggingface-cli login` (or set HF_TOKEN in your environment).\n"
    "  3. Re-run this script."
)
_BIRD_INSTRUCTIONS = (
    "BIRD is not on HuggingFace and is not auto-downloaded.\n"
    "  1. Download dev.zip from https://bird-bench.github.io/.\n"
    "  2. Unzip into {target}/dev/ so you have:\n"
    "       {target}/dev/dev.json\n"
    "       {target}/dev/dev_databases/<db_id>/<db_id>.sqlite\n"
    "  3. Re-run this script to verify, then `dvc add {target}` to track it."
)


def _default_root() -> Path:
    return Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data"))


def _spider_already_present(target: Path) -> bool:
    dev_json = target / "dev.json"
    db_dir = target / "database"
    if not dev_json.exists() or not db_dir.exists():
        return False
    return any(db_dir.glob("*/*.sqlite"))


def _bird_already_present(target: Path) -> bool:
    dev_json = target / "dev" / "dev.json"
    db_dir = target / "dev" / "dev_databases"
    if not dev_json.exists() or not db_dir.exists():
        return False
    return any(db_dir.glob("*/*.sqlite"))


@click.group()
def cli() -> None:
    """Download Spider/BIRD dev sets for evalforge."""


@cli.command()
@click.option(
    "--data-root",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Override $EVALFORGE_DATA_ROOT (default ./data).",
)
def spider(data_root: Path | None) -> None:
    """Fetch the Spider dev set from HuggingFace."""
    root = (data_root or _default_root()).resolve()
    target = root / "spider"
    if _spider_already_present(target):
        click.echo(f"Spider already present at {target}; skipping.")
        return

    target.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import (
            GatedRepoError,
            RepositoryNotFoundError,
        )
    except ImportError:  # pragma: no cover - declared in pyproject
        click.echo("huggingface_hub is not installed; run `uv sync`.", err=True)
        sys.exit(1)

    last_error: Exception | None = None
    for repo_id in _SPIDER_REPO_CANDIDATES:
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(target),
            )
            # premai-io/spider ships the dev split as validation.json next to
            # the SQLite databases under database/<db_id>/<db_id>.sqlite.
            # The loader expects dev.json, so copy it across (idempotent).
            validation_json = target / "validation.json"
            dev_json = target / "dev.json"
            if validation_json.exists() and not dev_json.exists():
                dev_json.write_bytes(validation_json.read_bytes())
            click.echo(f"Done. Recommended next step: dvc add {target}")
            return
        except (GatedRepoError, RepositoryNotFoundError) as e:
            last_error = e
            continue

    click.echo(_GATED_INSTRUCTIONS, err=True)
    if last_error is not None:
        click.echo(f"(underlying error: {type(last_error).__name__})", err=True)
    sys.exit(1)


@cli.command()
@click.option(
    "--data-root",
    type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
    default=None,
    help="Override $EVALFORGE_DATA_ROOT (default ./data).",
)
def bird(data_root: Path | None) -> None:
    """Print manual install instructions for the BIRD dev set."""
    root = (data_root or _default_root()).resolve()
    target = root / "bird"
    if _bird_already_present(target):
        click.echo(f"BIRD already present at {target}; skipping.")
        return

    click.echo(_BIRD_INSTRUCTIONS.format(target=target))
    sys.exit(1)


if __name__ == "__main__":
    cli()
