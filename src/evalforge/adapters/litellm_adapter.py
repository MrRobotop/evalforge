"""Concrete ``ModelAdapter`` backed by litellm's async completion API."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import litellm
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from evalforge.adapters._concurrency import provider_for, semaphore_for
from evalforge.adapters._pricing import compute_cost
from evalforge.adapters.base import ModelAdapter, ModelResponse

if TYPE_CHECKING:
    from evalforge.runner.cache import ResponseCache


def _response_cache_cls() -> type:
    """Resolve ``ResponseCache`` lazily to break the runner-adapters import cycle."""
    from evalforge.runner.cache import ResponseCache

    return ResponseCache


_RETRYABLE = (
    litellm.RateLimitError,
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.InternalServerError,
)


class LiteLLMAdapter(ModelAdapter):
    """Async adapter that calls any litellm-supported model.

    Per-call: cache lookup → provider semaphore → tenacity-retried
    ``litellm.acompletion`` → cost compute → cache write → return.
    """

    def __init__(
        self,
        model_id: str,
        *,
        cache: ResponseCache | None = None,
        concurrency_overrides: dict[str, int] | None = None,
    ) -> None:
        self.model_id = model_id
        self._cache = cache if cache is not None else _response_cache_cls()()
        # Apply overrides eagerly so the registry is set before any call.
        if concurrency_overrides:
            for prov, limit in concurrency_overrides.items():
                semaphore_for(prov, override=limit)

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
    ) -> ModelResponse:
        """Return cached or freshly-fetched ``ModelResponse`` for ``prompt``."""
        key = _response_cache_cls().make_key(
            model_id=self.model_id,
            system=system,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )

        cache_t0 = time.perf_counter()
        cached = self._cache.get(key)
        cache_ms = (time.perf_counter() - cache_t0) * 1000.0
        if cached is not None:
            return cached.model_copy(update={"cached": True, "latency_ms": cache_ms})

        provider = provider_for(self.model_id)
        sem = semaphore_for(provider)

        messages = self._build_messages(prompt, system)

        async with sem:
            t0 = time.perf_counter()
            raw_response = await self._retrying_acompletion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0

        text = raw_response.choices[0].message.content
        input_tokens = raw_response.usage.prompt_tokens
        output_tokens = raw_response.usage.completion_tokens
        cost = compute_cost(self.model_id, input_tokens, output_tokens)

        response = ModelResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            model_id=self.model_id,
            cached=False,
            raw=_safe_dump(raw_response),
        )
        self._cache.set(key, response)
        return response

    @staticmethod
    def _build_messages(prompt: str, system: str | None) -> list[dict[str, Any]]:
        if system is not None:
            return [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ]
        return [{"role": "user", "content": prompt}]

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type(_RETRYABLE),
        reraise=True,
    )
    async def _retrying_acompletion(self, **kwargs: Any) -> Any:
        return await litellm.acompletion(model=self.model_id, **kwargs)


def _safe_dump(raw: Any) -> dict[str, Any]:
    """Best-effort JSON-safe dict for the ``raw`` field."""
    if hasattr(raw, "model_dump"):
        try:
            dumped = raw.model_dump()
            if isinstance(dumped, dict):
                return dumped
        except Exception:  # pragma: no cover - defensive
            return {}
    return {}
