"""HumanEval dataset loader.

HumanEval is OpenAI's hand-curated Python code-generation benchmark
(164 problems, each a function signature + docstring + reference
solution + a ``check`` function with assertions). Loading shape
mirrors the SQL loaders so the orchestrator can treat HumanEval
as just another dataset:

- One ``HumanEvalExample`` row per task.
- ``load_humaneval()`` fetches via ``huggingface_hub`` from
  ``openai/openai_humaneval`` (already in the project's deps).
- Local-fixture override (``$EVALFORGE_HUMANEVAL_PATH``) so unit
  tests don't hit the network and contributors without HF auth
  can still smoke the loader.

The example field shapes the orchestrator wraps later:

- ``prompt`` -> ``_UniformExample.question`` (the LLM input).
- ``canonical_solution`` -> ``_UniformExample.gold`` (the reference).
- ``test`` -> ``ctx["test_code"]`` (consumed by ``pass_rate``).
- ``entry_point`` -> ``ctx["entry_point"]`` (the function name).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class HumanEvalExample(BaseModel):
    """One row of the HumanEval benchmark."""

    task_id: str
    prompt: str
    canonical_solution: str
    test: str
    entry_point: str

    model_config = ConfigDict(frozen=True, extra="ignore")


def load_humaneval() -> list[HumanEvalExample]:
    """Return all HumanEval examples, sorted by ``task_id``.

    Source resolution:

    1. If ``$EVALFORGE_HUMANEVAL_PATH`` is set, read the JSONL at that
       path. Useful for tests, CI, and contributors without HF auth.
    2. Otherwise, fetch the official ``openai/openai_humaneval`` test
       split via ``huggingface_hub`` and parse it.

    Errors loudly on duplicate ``task_id``s (a benchmark with
    duplicates would over-weight some examples in the headline mean).
    """
    override = os.environ.get("EVALFORGE_HUMANEVAL_PATH")
    rows: Iterator[dict]
    if override:
        rows = _load_jsonl(Path(override))
    else:
        rows = _load_from_huggingface()

    seen: set[str] = set()
    out: list[HumanEvalExample] = []
    for raw in rows:
        ex = HumanEvalExample.model_validate(raw)
        if ex.task_id in seen:
            raise ValueError(
                f"duplicate task_id {ex.task_id!r} in HumanEval source -- "
                "this would over-weight some examples in the headline mean."
            )
        seen.add(ex.task_id)
        out.append(ex)

    out.sort(key=lambda e: e.task_id)
    return out


def _load_jsonl(path: Path) -> Iterator[dict]:
    """Yield rows from a JSONL file. Skips blank lines."""
    with path.open(encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            yield json.loads(stripped)


def _load_from_huggingface() -> Iterator[dict]:
    """Fetch ``openai/openai_humaneval`` via ``huggingface_hub``.

    The dataset ships as a parquet file under the test split. We
    download it via ``hf_hub_download`` (no ``datasets`` library
    dependency required) and read it via pyarrow.
    """
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(
            repo_id="openai/openai_humaneval",
            filename="openai_humaneval/test-00000-of-00001.parquet",
            repo_type="dataset",
        )
    except Exception as e:
        raise RuntimeError(
            "Could not fetch openai/openai_humaneval from HuggingFace. "
            "Set $EVALFORGE_HUMANEVAL_PATH to a local JSONL copy as a "
            f"workaround. Underlying error: {e}"
        ) from e

    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    table = pq.read_table(path)
    yield from table.to_pylist()
