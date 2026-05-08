"""Unit tests for LiteLLMAdapter (no real network).

The litellm.acompletion call is monkeypatched with a stub that records its
kwargs and returns a small object mimicking litellm's response shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import litellm
import pytest

from evalforge.adapters._concurrency import _reset_for_tests as _reset_concurrency
from evalforge.adapters._pricing import _reset_warned_for_tests as _reset_pricing
from evalforge.adapters.litellm_adapter import LiteLLMAdapter
from evalforge.runner.cache import ResponseCache


@dataclass
class _StubMessage:
    content: str


@dataclass
class _StubChoice:
    message: _StubMessage


@dataclass
class _StubUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class _StubResponse:
    choices: list[_StubChoice]
    usage: _StubUsage
    model: str

    def model_dump(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "choices": [{"message": {"content": c.message.content}} for c in self.choices],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "completion_tokens": self.usage.completion_tokens,
            },
        }


@dataclass
class _AcompletionStub:
    """Captures kwargs from each call and returns the next configured response.

    ``responses`` may also contain Exception instances; those are raised.
    """

    responses: list[Any]
    calls: list[dict[str, Any]] = field(default_factory=list)
    cursor: int = 0

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses[self.cursor]
        self.cursor += 1
        if isinstance(item, BaseException):
            raise item
        return item


def _ok_response(
    text: str = "ok",
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    model: str = "gpt-4o-mini",
) -> _StubResponse:
    return _StubResponse(
        choices=[_StubChoice(_StubMessage(content=text))],
        usage=_StubUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
        model=model,
    )


@pytest.fixture(autouse=True)
def _reset_module_state() -> None:
    _reset_concurrency()
    _reset_pricing()


@pytest.fixture
def tmp_cache(tmp_path: Path) -> ResponseCache:
    return ResponseCache(tmp_path)


@pytest.mark.fast
async def test_successful_call_returns_populated_response(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_ok_response(text="pong")])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)
    response = await adapter.complete("ping")

    assert response.text == "pong"
    assert response.input_tokens == 100
    assert response.output_tokens == 50
    assert response.model_id == "gpt-4o-mini"
    assert response.cached is False
    assert response.latency_ms > 0
    assert response.cost_usd is not None and response.cost_usd > 0
    assert response.raw["model"] == "gpt-4o-mini"


@pytest.mark.fast
async def test_messages_translation_with_system(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_ok_response()])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)
    await adapter.complete("hello", system="be terse")

    assert len(stub.calls) == 1
    messages = stub.calls[0]["messages"]
    assert messages == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hello"},
    ]


@pytest.mark.fast
async def test_messages_translation_without_system(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_ok_response()])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)
    await adapter.complete("hello")

    assert stub.calls[0]["messages"] == [{"role": "user", "content": "hello"}]


@pytest.mark.fast
async def test_passes_through_temperature_max_tokens_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_ok_response()])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)
    await adapter.complete("hi", temperature=0.7, max_tokens=512, seed=42)

    kwargs = stub.calls[0]
    assert kwargs["temperature"] == 0.7
    assert kwargs["max_tokens"] == 512
    assert kwargs["seed"] == 42
    assert kwargs["model"] == "gpt-4o-mini"


@pytest.mark.fast
async def test_cache_hit_on_identical_call(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_ok_response(text="pong")])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)

    first = await adapter.complete("ping", system="be terse", seed=42)
    second = await adapter.complete("ping", system="be terse", seed=42)

    # acompletion must have been called exactly once.
    assert len(stub.calls) == 1

    # Both responses carry the same text and cost; only `cached` differs.
    assert first.text == second.text == "pong"
    assert first.cost_usd == second.cost_usd
    assert first.cached is False
    assert second.cached is True
    assert second.latency_ms < 50.0


@pytest.mark.fast
async def test_cache_miss_when_any_keyed_field_differs(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_ok_response(text="first"), _ok_response(text="second")])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)

    a = await adapter.complete("ping")
    b = await adapter.complete("ping", temperature=0.7)  # different temp

    assert len(stub.calls) == 2
    assert a.text == "first"
    assert b.text == "second"
    assert b.cached is False


def _rate_limit_error(message: str = "rate limited") -> litellm.RateLimitError:
    # litellm.RateLimitError signature varies by version; the cheapest
    # construction that works across recent versions is via the parent
    # APIError-style message-only kwargs.
    return litellm.RateLimitError(
        message=message,
        llm_provider="openai",
        model="gpt-4o-mini",
    )


@pytest.mark.fast
async def test_retry_on_transient_error_then_success(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    # Speed up the test: tenacity's wait_exponential(min=1) would add seconds
    # of sleep across retries. Patch tenacity's sleep to be a no-op.
    monkeypatch.setattr(
        "evalforge.adapters.litellm_adapter.litellm.acompletion",
        _AcompletionStub(
            responses=[
                _rate_limit_error(),
                _rate_limit_error(),
                _ok_response(text="finally"),
            ]
        ),
    )
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda *_: None)
    monkeypatch.setattr("asyncio.sleep", _async_noop)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)
    response = await adapter.complete("ping")

    assert response.text == "finally"
    # Stub should have been invoked exactly 3 times.
    stub = litellm.acompletion  # type: ignore[assignment]
    assert isinstance(stub, _AcompletionStub)
    assert stub.cursor == 3


async def _async_noop(*_args: object, **_kwargs: object) -> None:
    return None


def _auth_error() -> litellm.AuthenticationError:
    return litellm.AuthenticationError(
        message="bad key",
        llm_provider="openai",
        model="gpt-4o-mini",
    )


@pytest.mark.fast
async def test_non_retryable_error_propagates(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_auth_error(), _ok_response()])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)

    with pytest.raises(litellm.AuthenticationError):
        await adapter.complete("ping")

    # Stub called exactly once — no retries.
    assert stub.cursor == 1


@pytest.mark.fast
async def test_non_retryable_error_does_not_write_to_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_auth_error()])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)
    with pytest.raises(litellm.AuthenticationError):
        await adapter.complete("ping")

    # Cache must be empty for this key.
    key = ResponseCache.make_key(
        model_id="gpt-4o-mini",
        system=None,
        prompt="ping",
        temperature=0.0,
        max_tokens=1024,
        seed=None,
    )
    assert tmp_cache.get(key) is None


@pytest.mark.fast
async def test_cost_matches_compute_cost_for_known_model(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    from evalforge.adapters._pricing import compute_cost

    stub = _AcompletionStub(
        responses=[_ok_response(prompt_tokens=200_000, completion_tokens=400_000)]
    )
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)
    response = await adapter.complete("ping")

    expected = compute_cost("gpt-4o-mini", 200_000, 400_000)
    assert response.cost_usd == pytest.approx(expected)


@pytest.mark.fast
async def test_cost_is_none_when_pricing_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_cache: ResponseCache
) -> None:
    stub = _AcompletionStub(responses=[_ok_response(model="model-with-no-pricing")])
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("model-with-no-pricing", cache=tmp_cache)

    with pytest.warns(UserWarning, match="no pricing entry"):
        response = await adapter.complete("ping")

    assert response.cost_usd is None
    assert response.text == "ok"


@pytest.mark.fast
def test_concurrency_overrides_applied_at_construction(
    tmp_cache: ResponseCache,
) -> None:
    from evalforge.adapters._concurrency import semaphore_for

    LiteLLMAdapter(
        "gpt-4o-mini",
        cache=tmp_cache,
        concurrency_overrides={"openai": 3},
    )
    sem = semaphore_for("openai")
    assert sem._value == 3  # type: ignore[attr-defined]


@pytest.mark.fast
def test_safe_dump_returns_empty_when_raw_has_no_model_dump() -> None:
    from evalforge.adapters.litellm_adapter import _safe_dump

    # Plain values have no model_dump; _safe_dump returns {}.
    assert _safe_dump("just a string") == {}
    assert _safe_dump(123) == {}
    assert _safe_dump(None) == {}
