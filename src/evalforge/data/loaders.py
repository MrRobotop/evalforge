"""Spider and BIRD dev-set loaders.

Both loaders read JSON files laid out under a directory rooted at
``$EVALFORGE_DATA_ROOT`` (default ``./data``) and emit ``EvalExample``
instances. They never validate gold SQL — that's the job of the slow
dataset-health test in tests/slow/.
"""

from __future__ import annotations

import json
import os
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Literal

from evalforge.data.schema import EvalExample


def _data_root() -> Path:
    return Path(os.environ.get("EVALFORGE_DATA_ROOT", "./data")).resolve()


def _load_dev(
    *,
    dataset_name: Literal["spider", "bird"],
    dev_json: Path,
    db_root: Path,
    sql_field: str,
    evidence_field: str | None,
    difficulty_default: str,
) -> list[EvalExample]:
    if not dev_json.exists():
        raise FileNotFoundError(
            f"{dataset_name} dev set not found at {dev_json}. "
            f"Run scripts/download_data.py {dataset_name} to fetch it."
        )

    raw = json.loads(dev_json.read_text())
    seq_per_db: dict[str, int] = defaultdict(int)
    examples: list[EvalExample] = []

    for idx, entry in enumerate(raw):
        db_id = entry.get("db_id")
        question = (entry.get("question") or "").strip()
        gold_sql = (entry.get(sql_field) or "").strip()
        difficulty = entry.get("difficulty") or difficulty_default
        evidence = entry.get(evidence_field) if evidence_field else None

        if not db_id:
            warnings.warn(
                f"{dataset_name} example {idx}: missing db_id; skipping",
                stacklevel=3,
            )
            continue
        if not gold_sql:
            warnings.warn(
                f"{dataset_name} example {idx} ({db_id}): empty gold SQL; skipping",
                stacklevel=3,
            )
            continue
        if not question:
            warnings.warn(
                f"{dataset_name} example {idx} ({db_id}): empty question; skipping",
                stacklevel=3,
            )
            continue

        db_path = db_root / db_id / f"{db_id}.sqlite"
        if not db_path.exists():
            warnings.warn(
                f"{dataset_name} example {idx} ({db_id}): db file missing at {db_path}; skipping",
                stacklevel=3,
            )
            continue

        seq_per_db[db_id] += 1
        seq = seq_per_db[db_id]
        ex_id = f"{dataset_name}_{db_id}_{seq:04d}"
        examples.append(
            EvalExample(
                id=ex_id,
                question=question,
                db_id=db_id,
                gold_sql=gold_sql,
                difficulty=str(difficulty),
                dataset_name=dataset_name,
                evidence=evidence,
                db_path=db_path,
            )
        )

    examples.sort(key=lambda e: e.id)
    return examples


def load_spider_dev() -> list[EvalExample]:
    """Load Spider's dev split from ``$EVALFORGE_DATA_ROOT/spider``."""
    root = _data_root()
    return _load_dev(
        dataset_name="spider",
        dev_json=root / "spider" / "dev.json",
        db_root=root / "spider" / "database",
        sql_field="query",
        evidence_field=None,
        difficulty_default="unknown",
    )


def load_bird_dev() -> list[EvalExample]:
    """Load BIRD's dev split from ``$EVALFORGE_DATA_ROOT/bird``."""
    root = _data_root()
    return _load_dev(
        dataset_name="bird",
        dev_json=root / "bird" / "dev" / "dev.json",
        db_root=root / "bird" / "dev" / "dev_databases",
        sql_field="SQL",
        evidence_field="evidence",
        difficulty_default="unknown",
    )
