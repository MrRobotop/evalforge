"""Smoke tests for scripts/download_data.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner


@pytest.mark.fast
def test_cli_help_runs() -> None:
    from scripts.download_data import cli

    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "spider" in result.output
    assert "bird" in result.output


@pytest.mark.fast
def test_spider_subcommand_help_runs() -> None:
    from scripts.download_data import cli

    result = CliRunner().invoke(cli, ["spider", "--help"])
    assert result.exit_code == 0
    assert "--data-root" in result.output


@pytest.mark.fast
def test_spider_skips_when_already_present(tmp_path: Path) -> None:
    from scripts.download_data import cli

    # Lay out the canonical "already present" structure.
    target = tmp_path / "spider"
    (target / "database" / "tiny").mkdir(parents=True)
    (target / "database" / "tiny" / "tiny.sqlite").write_bytes(b"placeholder")
    (target / "dev.json").write_text("[]")

    result = CliRunner().invoke(cli, ["spider", "--data-root", str(tmp_path)])
    assert result.exit_code == 0
    assert "already present" in result.output.lower()


@pytest.mark.fast
def test_bird_subcommand_prints_manual_instructions(tmp_path: Path) -> None:
    from scripts.download_data import cli

    result = CliRunner().invoke(cli, ["bird", "--data-root", str(tmp_path)])
    # BIRD is manual-only when data is absent; exits non-zero with instructions.
    assert result.exit_code == 1
    assert "bird-bench.github.io" in result.output.lower()


@pytest.mark.fast
def test_bird_skips_when_already_present(tmp_path: Path) -> None:
    from scripts.download_data import cli

    target = tmp_path / "bird" / "dev"
    (target / "dev_databases" / "tiny").mkdir(parents=True)
    (target / "dev_databases" / "tiny" / "tiny.sqlite").write_bytes(b"placeholder")
    (target / "dev.json").write_text("[]")

    result = CliRunner().invoke(cli, ["bird", "--data-root", str(tmp_path)])
    assert result.exit_code == 0
    assert "already present" in result.output.lower()
