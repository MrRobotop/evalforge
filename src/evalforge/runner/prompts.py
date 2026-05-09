"""Versioned generation prompts and SQL extraction.

The generation prompt is the *single conventional prompt every model
sees* during an experiment. We treat it as a first-class versioned
artifact (same as judge prompts) so accuracy shifts across runs can be
attributed to model vs prompt vs dataset.

``extract_sql`` post-processes the model's free-form response into a
single SQL statement. It strips markdown fences, language tags,
preambles like ``"Here's the SQL:"``, and trailing semicolons. If the
response can't be coerced to non-empty SQL, ``extract_sql`` returns
``""`` — the orchestrator surfaces this as an empty prediction (which
the metrics then score as wrong via the predicted_error path).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GenerationPrompt:
    """A versioned (system, user_template) pair for SQL generation.

    ``user_template`` accepts ``{schema_text}`` and ``{question}``
    placeholders.
    """

    version: str
    system: str
    user_template: str

    def render(self, *, schema_text: str, question: str) -> str:
        """Substitute ``schema_text`` and ``question`` into the user template."""
        return self.user_template.format(
            schema_text=schema_text or "(schema omitted)",
            question=question,
        )


GENERATION_V1 = GenerationPrompt(
    version="generation.v1",
    system=(
        "You are an expert SQL writer. Given a SQLite schema and a "
        "natural-language question, produce a single SELECT statement "
        "that answers the question. Output only the SQL — no markdown "
        "fences, no preamble, no explanation, no trailing semicolon."
    ),
    user_template=("Schema:\n{schema_text}\n\nQuestion:\n{question}\n\nSQL:"),
)


ALL_GENERATION_PROMPTS: dict[str, GenerationPrompt] = {
    GENERATION_V1.version: GENERATION_V1,
}


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_PREAMBLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*(?:here(?:'s| is)|sure|the sql|sql:?)[^\n]*\n", re.IGNORECASE),
    re.compile(r"^\s*(?:answer|query):?[^\n]*\n", re.IGNORECASE),
)


def extract_sql(response_text: str) -> str:
    """Return a single SQL statement extracted from the model's response.

    Returns ``""`` when no SQL can be recovered (caller should treat
    this as an empty prediction, scored wrong by the metrics).
    """
    if not response_text or not response_text.strip():
        return ""

    text = response_text.strip()

    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1).strip()

    for pattern in _PREAMBLE_PATTERNS:
        text = pattern.sub("", text, count=1).strip()

    # Take the first non-blank chunk before any obvious narrative tail.
    # Spider/BIRD predictions are single statements; we just need to
    # avoid concatenating an explanation on the back.
    if "\n\n" in text:
        text = text.split("\n\n", 1)[0].strip()

    text = text.rstrip(";").strip()
    return text


HUMANEVAL_V1 = GenerationPrompt(
    version="humaneval.v1",
    system=(
        "You are an expert Python developer. Given a function signature "
        "and docstring, return the *complete function definition* (signature "
        "+ body) so it can be executed against the docstring's test cases. "
        "Output only Python code, no markdown fences and no explanation."
    ),
    # HumanEval prompts already contain the full function signature +
    # docstring; the question text IS the prompt. The schema slot is
    # unused for code generation.
    user_template="{question}",
)


ALL_GENERATION_PROMPTS[HUMANEVAL_V1.version] = HUMANEVAL_V1


_PY_FENCE = re.compile(r"```(?:python|py)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def extract_python(response_text: str) -> str:
    """Return Python code extracted from the model's response.

    Strips markdown fences (```python ... ``` or bare ``` blocks) and
    returns the inner block; otherwise returns the response stripped.
    Empty / whitespace-only responses become ``""`` so the metric's
    error path classifies them cleanly rather than the sandbox erroring
    on a missing function definition.
    """
    if not response_text or not response_text.strip():
        return ""
    text = response_text.strip()
    fence = _PY_FENCE.search(text)
    if fence:
        return fence.group(1).strip()
    return text
