"""Mock model adapter for testing and dry-runs.

Lets users (and tests) drive the orchestrator end-to-end without API
keys. Two modes:

- ``text="..."``: every call returns the same canned text.
- ``responses_by_question={"q1": "SELECT 1", ...}``: per-question
  canned responses keyed by the question string. Useful for staging
  experiments where you want predictable per-example behavior (e.g.
  "model A is correct on these 3 examples, wrong on these 2").
"""

from __future__ import annotations

from evalforge.adapters.base import ModelAdapter, ModelResponse


class MockAdapter(ModelAdapter):
    """Deterministic ``ModelAdapter`` for tests and dry-runs."""

    def __init__(
        self,
        *,
        model_id: str = "mock",
        text: str = "SELECT 1",
        responses_by_question: dict[str, str] | None = None,
    ) -> None:
        self.model_id = model_id
        self._text = text
        self._by_question = responses_by_question or {}
        self.calls: list[dict[str, object]] = []

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
    ) -> ModelResponse:
        """Return a deterministic ``ModelResponse``; record the call args."""
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
            }
        )
        text = self._lookup(prompt)
        return ModelResponse(
            text=text,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            cost_usd=0.0,
            latency_ms=0.5,
            model_id=self.model_id,
        )

    def _lookup(self, prompt: str) -> str:
        # Try to find a question substring match in the rendered prompt.
        for question, response_text in self._by_question.items():
            if question in prompt:
                return response_text
        return self._text
