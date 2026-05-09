"""Abstract base ``ModelAdapter`` and the uniform ``ModelResponse``."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict


class ModelResponse(BaseModel):
    """One model invocation's outcome — uniform across providers.

    ``cost_usd`` is ``None`` only when the model_id has no entry in
    ``pricing.yaml``; the adapter emits a one-time warning in that case so
    the gap is visible without spamming long eval logs.

    ``cached`` distinguishes responses returned from disk from fresh calls;
    ``cost_usd`` is preserved on cache hits (already-paid truth) so cost
    reports reflect lifetime spend.
    """

    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    latency_ms: float
    model_id: str
    cached: bool = False
    raw: dict[str, Any] = {}

    model_config = ConfigDict(frozen=True)


class ModelAdapter(ABC):
    """Async interface for calling a single model.

    Subclasses set ``model_id`` in ``__init__`` and implement ``complete``.
    """

    model_id: str

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
    ) -> ModelResponse:
        """Return a ``ModelResponse`` for ``prompt`` from the underlying model."""
