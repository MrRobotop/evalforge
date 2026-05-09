"""Versioned prompt templates for the LLM judge.

Three variants ship today:

- ``zero_shot.v1`` — minimal instruction. Ask whether the predicted SQL
  is semantically correct given the question and gold SQL. Tests the
  model's prior; provides a floor for what calibration tells us.
- ``rubric.v1`` — same task with an explicit list of what counts as
  "correct" (right tables, right columns, right filters, right
  aggregation, schema-equivalent results). The rubric also tells the
  model when *to* call something correct (alias differences, equivalent
  predicates, row-order differences when no ORDER BY).
- ``few_shot.v1`` — rubric + four worked examples (two correct, two
  incorrect with diagnoses). Tests whether explicit demonstrations
  push kappa up over rubric-only.

All variants share a single output contract: the model must return a
JSON object with exactly the keys ``correct`` (bool), ``confidence``
(float in [0, 1]), and ``reasoning`` (string, ≤ 2 sentences). The
calibration script and the LLMJudge parser depend on this contract.

Versioning rule: if you change a prompt's *meaning* (not just typos),
bump the version. The version is recorded on every JudgeVerdict so
kappa shifts can be attributed to the prompt rather than the model or
the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class JudgePrompt:
    """A versioned (system, user_template) pair.

    ``user_template`` uses ``str.format`` placeholders: ``{question}``,
    ``{gold_sql}``, ``{predicted_sql}``, ``{schema_text}``.
    """

    version: str
    system: str
    user_template: str

    def render(
        self,
        *,
        question: str,
        gold_sql: str,
        predicted_sql: str,
        schema_text: str = "",
    ) -> str:
        """Substitute the example fields into ``user_template``."""
        return self.user_template.format(
            question=question,
            gold_sql=gold_sql,
            predicted_sql=predicted_sql,
            schema_text=schema_text or "(schema omitted)",
        )


_OUTPUT_CONTRACT = (
    "Return ONLY a JSON object with these exact keys:\n"
    '  "correct": boolean — true iff the predicted SQL would produce a '
    "result set semantically equivalent to the gold SQL on the given schema.\n"
    '  "confidence": number in [0, 1] — your self-assessed confidence.\n'
    '  "reasoning": string — one or two sentences explaining your call.\n'
    "Do not wrap the JSON in markdown fences. Do not add any text before "
    "or after the object."
)


ZERO_SHOT_V1 = JudgePrompt(
    version="zero_shot.v1",
    system=(f"You are an SQL expert grading another model's answer. {_OUTPUT_CONTRACT}"),
    user_template=(
        "Question:\n{question}\n\n"
        "Gold SQL:\n{gold_sql}\n\n"
        "Predicted SQL:\n{predicted_sql}\n\n"
        "Schema:\n{schema_text}\n"
    ),
)


_RUBRIC = (
    "Mark CORRECT iff the predicted SQL satisfies all of:\n"
    "  - Returns the same set of rows as the gold (multiset, unless gold "
    "has a top-level ORDER BY in which case order matters).\n"
    "  - Returns the same columns in the same order; aliasing is OK as "
    "long as the underlying values match.\n"
    "  - Uses tables/columns that actually exist in the schema.\n"
    "Mark INCORRECT for any of:\n"
    "  - Different tables, different filter logic, different aggregation, "
    "or extra/missing columns.\n"
    "  - Syntactically invalid SQL.\n"
    "  - Returns a strict subset or superset of the gold rows.\n"
    "Stylistic differences (whitespace, casing, alias names, equivalent "
    "predicates such as BETWEEN vs >= AND <=) are NOT grounds to mark "
    "incorrect."
)


RUBRIC_V1 = JudgePrompt(
    version="rubric.v1",
    system=(
        f"You are an SQL expert grading another model's answer.\n\n{_RUBRIC}\n\n{_OUTPUT_CONTRACT}"
    ),
    user_template=ZERO_SHOT_V1.user_template,
)


_FEW_SHOT_EXAMPLES = """\
Example 1 — CORRECT (alias-only difference):
  Gold:      SELECT count(*) AS n FROM orders
  Predicted: SELECT count(*) FROM orders
  Reasoning: Same scalar; alias on the gold doesn't change the value.

Example 2 — CORRECT (equivalent predicate):
  Gold:      SELECT name FROM users WHERE age BETWEEN 1 AND 3
  Predicted: SELECT name FROM users WHERE age >= 1 AND age <= 3
  Reasoning: BETWEEN is equivalent to the >= AND <= pair on the same column.

Example 3 — INCORRECT (different filter):
  Gold:      SELECT name FROM users WHERE age > 30
  Predicted: SELECT name FROM users WHERE age > 50
  Reasoning: Different threshold yields different rows; not equivalent.

Example 4 — INCORRECT (extra column):
  Gold:      SELECT name FROM users
  Predicted: SELECT name, age FROM users
  Reasoning: Predicted includes an extra column the gold does not return.
"""


FEW_SHOT_V1 = JudgePrompt(
    version="few_shot.v1",
    system=(
        "You are an SQL expert grading another model's answer.\n\n"
        f"{_RUBRIC}\n\n"
        f"{_FEW_SHOT_EXAMPLES}\n"
        f"{_OUTPUT_CONTRACT}"
    ),
    user_template=ZERO_SHOT_V1.user_template,
)


ALL_PROMPTS: dict[str, JudgePrompt] = {
    ZERO_SHOT_V1.version: ZERO_SHOT_V1,
    RUBRIC_V1.version: RUBRIC_V1,
    FEW_SHOT_V1.version: FEW_SHOT_V1,
}
