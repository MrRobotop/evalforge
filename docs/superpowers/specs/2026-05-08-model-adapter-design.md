# Model Adapter Layer — Design

**Status:** Approved 2026-05-08
**Owner:** Rishabh Patil
**Phase:** 3 of evalforge
**Depends on:** Phase 1 (`src/evalforge/execution/`) and Phase 2 (`src/evalforge/data/`) only at the dependency-graph level — Phase 3 introduces no new direct calls into either, but the adapter is what every downstream metric and runner phase will use to actually invoke models.

---

## 1. Problem & Goals

A unified async interface for calling any model — closed-source SaaS, open-weights via hosted provider, or local Ollama — that:

1. Returns a uniform, fully-typed `ModelResponse` regardless of upstream provider quirks.
2. Caches responses on disk by exact request shape, so reruns of an eval are nearly free and deterministic.
3. Retries only on transient errors (rate limits, timeouts, 5xx, connection errors) with exponential backoff; everything else propagates immediately.
4. Caps in-flight requests per provider with a shared semaphore so all adapters for the same provider respect one budget.
5. Tracks input/output token counts and dollar cost per call. Cost is `None` when pricing data is unknown for that model_id, with a one-time warning per missing model.

Success criteria:

- A second identical `complete(...)` call returns a cached response in < 50 ms with `cached=True`.
- A monkey-patched transient failure followed by success returns the success response and never raises.
- A monkey-patched non-retryable failure propagates without retry.
- A real-API integration test (skipped without keys) returns a populated response with non-zero tokens and cost.

---

## 2. Locked Decisions

| Decision | Choice | Rationale |
|---|---|---|
| `complete()` signature | `complete(prompt, *, system=None, temperature=0.0, max_tokens=1024, seed=None) -> ModelResponse` | Real eval prompts have system + user roles. The adapter translates internally to litellm's `messages` list. |
| Cache key contents | sha256 over `model_id`, `system`, `prompt`, `temperature`, `max_tokens`, `seed` | All deterministic inputs that affect output. `max_tokens` matters because it can truncate. `system` matters because identical prompts under different system messages diverge. |
| Pricing miss | `cost_usd=None` on the response + `warnings.warn` once per model_id | Doesn't block eval runs; the gap is visible on the response and in logs without spamming a 1000-example run. |
| Cache backend | `diskcache.Cache` at `$EVALFORGE_CACHE_DIR` (default `./.cache/evalforge/responses`) | Project-local, gitignored, env-overridable per CI matrix. |
| Cached response cost | Preserve the original `cost_usd` (don't zero it on cache hit) | Cost reports reflect real spend; zeroing on cache hit makes "total spend" curves drift down across reruns and obscures truth. The `cached=True` flag is the disambiguator — anyone wanting "cash spent this run" can filter on it. |
| Concurrency semaphores | Module-level singletons keyed by provider name | Two `LiteLLMAdapter` instances for the same provider share one limit. Per-instance semaphores would silently double rate-limit pressure. |
| Retry library | `tenacity` (`stop_after_attempt(5)`, `wait_exponential(multiplier=1, min=1, max=30)`) | Already a project dep. Exponential backoff with a 30s cap is sane for both rate limits and transient 5xx. |
| Retryable exceptions | `(litellm.RateLimitError, litellm.Timeout, litellm.APIConnectionError, litellm.InternalServerError)` | Anything else (auth, bad request, content filter) is a configuration bug — surface it now, don't burn 5 attempts. |
| `raw` field | `dict[str, Any]` | JSON-serializable so it survives diskcache + future serialization layers. Not opaque-but-typed because the upstream payload shape varies per provider. |
| Storage in cache | `ModelResponse.model_dump()` (a dict) | More durable across Pydantic versions than pickling the model. |

---

## 3. Module Layout

```
src/evalforge/adapters/
  __init__.py            (modify) — re-export public API
  base.py                (create) — ModelAdapter ABC + ModelResponse Pydantic
  litellm_adapter.py     (create) — LiteLLMAdapter
  pricing.yaml           (create) — per-model $/1M-tokens table
  _pricing.py            (create) — load pricing.yaml, compute_cost, warn-once
  _concurrency.py        (create) — provider_for, provider-semaphore registry

src/evalforge/runner/
  __init__.py            (modify) — re-export ResponseCache
  cache.py               (create) — ResponseCache wrapping diskcache

tests/
  unit/adapters/
    __init__.py          (create) — package marker
    test_response.py     (create)
    test_pricing.py      (create)
    test_concurrency.py  (create)
    test_litellm_adapter.py (create)
  unit/runner/
    __init__.py          (create) — package marker
    test_cache.py        (create)
  integration/
    test_litellm_real.py (create) — @pytest.mark.integration
```

**Modifications outside source layout:**

- `.gitignore` — add `.cache/evalforge/` so the response cache never gets committed.
- `CHANGELOG.md` — append `[Unreleased]` entry.

No `pyproject.toml` changes — `litellm`, `tenacity`, `diskcache`, `pyyaml` are already declared.

---

## 4. `ModelResponse` — Public Contract

```python
from typing import Any
from pydantic import BaseModel, ConfigDict


class ModelResponse(BaseModel):
    """One model invocation's outcome — uniform across providers."""

    text: str                          # generated text only (no role/preamble wrapping)
    input_tokens: int                  # >= 0
    output_tokens: int                 # >= 0
    cost_usd: float | None             # None iff pricing.yaml has no entry for model_id
    latency_ms: float                  # wall-clock for this call (cached calls report disk-read ms)
    model_id: str                      # echoed back; what the caller requested
    cached: bool = False               # True iff returned from disk cache
    raw: dict[str, Any] = {}           # opaque litellm response payload, JSON-safe

    model_config = ConfigDict(frozen=True)
```

Invariants enforced by the adapter (not by Pydantic): `input_tokens >= 0`, `output_tokens >= 0`, `latency_ms > 0`. Pydantic enforces only static shape.

---

## 5. `ModelAdapter` ABC

```python
from abc import ABC, abstractmethod


class ModelAdapter(ABC):
    """Async interface for calling a single model."""

    model_id: str  # set in __init__ by subclasses

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = None,
    ) -> ModelResponse: ...
```

Concrete adapters subclass this. Phase 3 ships exactly one: `LiteLLMAdapter`.

---

## 6. `LiteLLMAdapter` — Behavior

### Construction

```python
LiteLLMAdapter(
    model_id: str,
    *,
    cache: ResponseCache | None = None,                # default: shared module-level cache
    concurrency_overrides: dict[str, int] | None = None,
)
```

`concurrency_overrides` lets a caller bump or reduce a provider's limit *for the registry*, not just for that adapter. If two adapters override the same provider with different values, the *last constructed* adapter's value wins. This is intentional: there is one limit per provider, period.

### Per-call behavior, in order

1. **Build cache key** — `sha256(json.dumps({...}, sort_keys=True)).hexdigest()` over `{model_id, system, prompt, temperature, max_tokens, seed}`.
2. **Cache lookup.** If hit:
   - Reconstruct `ModelResponse.model_validate(stored_dict)`.
   - Override `cached=True` and `latency_ms=<actual disk-read ms>`.
   - Preserve `cost_usd` as stored (don't zero it).
   - Return.
3. **Resolve provider** — `_concurrency.provider_for(model_id)`.
4. **Acquire semaphore** — `_concurrency.semaphore_for(provider, override=concurrency_overrides.get(provider))` — registry-keyed singleton; first call constructs, subsequent calls return the same `asyncio.Semaphore`.
5. **Build messages list** —
   - With system: `[{"role": "system", "content": system}, {"role": "user", "content": prompt}]`.
   - Without system: `[{"role": "user", "content": prompt}]`.
6. **Call `litellm.acompletion` under tenacity retry:**
   ```python
   @retry(
       stop=stop_after_attempt(5),
       wait=wait_exponential(multiplier=1, min=1, max=30),
       retry=retry_if_exception_type((
           litellm.RateLimitError,
           litellm.Timeout,
           litellm.APIConnectionError,
           litellm.InternalServerError,
       )),
       reraise=True,
   )
   async def _call():
       return await litellm.acompletion(
           model=self.model_id,
           messages=messages,
           temperature=temperature,
           max_tokens=max_tokens,
           seed=seed,
       )
   ```
   Time the call with `time.perf_counter()`.
7. **Extract fields** from the litellm response: `text = resp.choices[0].message.content`, `input_tokens = resp.usage.prompt_tokens`, `output_tokens = resp.usage.completion_tokens`. Convert to `dict` for `raw` via `resp.model_dump()` (litellm's response is a Pydantic model itself).
8. **Compute cost** — `_pricing.compute_cost(model_id, input_tokens, output_tokens)`.
9. **Construct `ModelResponse(..., cached=False)`**.
10. **Write to cache** — `cache.set(key, response)`. Cache stores `response.model_dump()`.
11. **Return.**

### Concurrency limits (defaults)

| Provider | Default limit | Reasoning |
|---|---|---|
| `openai` | 8 | OpenAI rate limits are generous on tier 2+. |
| `anthropic` | 4 | More conservative; paid tiers cap at lower req/s for non-Tier-3 accounts. |
| `groq` | 8 | High throughput per their public limits. |
| `ollama` | 2 | Local; CPU-bound. |
| `unknown` | 4 | Conservative default for new providers. |

Overrides are merged at adapter construction; the resulting registry value persists for the process lifetime.

### Provider detection

```python
def provider_for(model_id: str) -> str:
    if "/" in model_id:
        return model_id.split("/", 1)[0]   # "groq/llama" -> "groq"
    if model_id.startswith(("gpt-", "o1-", "o3-", "o4-")):
        return "openai"
    if model_id.startswith("claude-"):
        return "anthropic"
    return "unknown"
```

Litellm's own routing handles the actual API selection; provider detection here exists *only* to pick the right semaphore.

---

## 7. `_pricing.py` — Internal Pricing Helper

```python
def load_pricing(path: Path | None = None) -> dict[str, dict[str, float]]: ...
    # Returns {model_id: {"input": float, "output": float}}
    # Reads adapters/pricing.yaml by default. Cached on first load.

def compute_cost(model_id: str, input_tokens: int, output_tokens: int) -> float | None:
    # Look up pricing. On miss, warn-once and return None.
    # On hit: (input_tokens / 1e6) * input_price + (output_tokens / 1e6) * output_price.
```

Module-level `_warned: set[str]` tracks which model_ids have already produced a missing-pricing warning. `_pricing.py` exposes a private `_reset_warned_for_tests()` helper so unit tests that exercise the warn path can clear state between tests and stay order-independent.

`pricing.yaml` schema:

```yaml
# evalforge model pricing — $ per 1M tokens
# Last updated: 2026-05-08
# Maintainer: keep in sync with provider pricing pages.

gpt-4o-mini: {input: 0.150, output: 0.600}
gpt-4o:      {input: 2.500, output: 10.000}

claude-haiku-4-5-20251001: {input: 1.000, output: 5.000}
claude-sonnet-4-6:         {input: 3.000, output: 15.000}
claude-opus-4-7:           {input: 15.000, output: 75.000}

groq/llama-3.3-70b-versatile: {input: 0.590, output: 0.790}

ollama/qwen2.5-coder:32b: {input: 0.0, output: 0.0}
```

(Local models are listed at $0/M with the comment "local" so the runner still reports token counts and treats them uniformly.)

---

## 8. `_concurrency.py` — Internal

```python
def provider_for(model_id: str) -> str: ...

# Module-level registry; lazily populated.
_semaphores: dict[str, asyncio.Semaphore] = {}
_DEFAULT_LIMITS = {"openai": 8, "anthropic": 4, "groq": 8, "ollama": 2, "unknown": 4}

def semaphore_for(provider: str, override: int | None = None) -> asyncio.Semaphore:
    # If override is given and either the provider isn't in the registry yet
    # or the override differs, replace the registry entry with a new
    # Semaphore at the override value. Otherwise return the existing entry,
    # constructing it from _DEFAULT_LIMITS on first lookup.
```

The "last override wins" behavior is documented in the LiteLLMAdapter docstring.

---

## 9. `ResponseCache` (`runner/cache.py`)

```python
class ResponseCache:
    def __init__(self, directory: Path | str | None = None) -> None: ...
        # Default: $EVALFORGE_CACHE_DIR or ./.cache/evalforge/responses
        # Backed by diskcache.Cache(self._dir).

    @staticmethod
    def make_key(
        *,
        model_id: str,
        system: str | None,
        prompt: str,
        temperature: float,
        max_tokens: int,
        seed: int | None,
    ) -> str:
        # sha256 over json.dumps({...}, sort_keys=True). hexdigest.

    def get(self, key: str) -> ModelResponse | None:
        # Returns None on miss. On hit, ModelResponse.model_validate(stored_dict).

    def set(self, key: str, response: ModelResponse) -> None:
        # Stores response.model_dump().

    def close(self) -> None: ...

    def __enter__(self) -> "ResponseCache": ...
    def __exit__(self, *_): ...
```

`make_key` is a `@staticmethod` so callers (the adapter) don't need a cache instance just to compute a key.

---

## 10. Test Plan

### `tests/unit/adapters/test_response.py` — `@pytest.mark.fast`

- `model_dump` / `model_validate` round-trip with all fields populated.
- `frozen=True` enforced (mutation raises).
- Default `cached is False`, default `raw == {}`.
- `cost_usd` accepts `None`.

### `tests/unit/adapters/test_pricing.py` — `@pytest.mark.fast`

- `compute_cost("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.150 + 0.600)`.
- `compute_cost("ollama/qwen2.5-coder:32b", 100, 100) == 0.0`.
- `compute_cost("does-not-exist", 100, 100) is None`; emits exactly one `UserWarning` matching `"no pricing entry"`. A second call with the same model_id emits no second warning.
- `load_pricing()` parses YAML into `{model_id: {input: float, output: float}}` and contains a sentinel known model.

### `tests/unit/adapters/test_concurrency.py` — `@pytest.mark.fast`

- `provider_for("gpt-4o-mini") == "openai"`.
- `provider_for("o1-preview") == "openai"`.
- `provider_for("claude-sonnet-4-6") == "anthropic"`.
- `provider_for("groq/llama-3.3-70b") == "groq"`.
- `provider_for("ollama/qwen") == "ollama"`.
- `provider_for("totally-novel-model") == "unknown"`.
- `semaphore_for("openai")` returns the same object on repeated calls; `_value` (or equivalent introspection) reflects the default limit.
- `semaphore_for("openai", override=2)` replaces the registry entry; subsequent default-call returns the override-2 semaphore.
- Concurrency cap exercised: spawn 5 coroutines that each await the semaphore, increment a shared counter, sleep, decrement; assert observed peak count ≤ 2 when override=2.

### `tests/unit/adapters/test_litellm_adapter.py` — `@pytest.mark.fast`

Stub `litellm.acompletion` via `monkeypatch`. Stub returns a small dataclass-like object with `choices[0].message.content`, `usage.prompt_tokens`, `usage.completion_tokens`, plus a `model_dump()` returning a JSON-safe dict.

- `test_successful_call_returns_populated_response` — every `ModelResponse` field populated, `cached is False`, `latency_ms > 0`.
- `test_translate_system_and_prompt_into_messages_list` — capture the kwargs passed to the stub; with `system` provided assert `messages == [{"role":"system","content":...},{"role":"user","content":...}]`; without `system` assert single-user message.
- `test_cache_hit_on_identical_call` — two calls with same args; stub called exactly once; second response has `cached=True`, `latency_ms < 50`, `cost_usd` preserved.
- `test_retry_on_transient_error_then_success` — first 2 stub invocations raise `litellm.RateLimitError`, third returns success; final response is the success payload; stub call count == 3.
- `test_non_retryable_error_propagates` — stub raises `litellm.AuthenticationError`; the adapter call raises the same exception; stub call count == 1; cache untouched.
- `test_cost_computed_from_token_counts` — stub returns known token counts for known model; `cost_usd` matches `compute_cost`.
- `test_cost_is_none_when_pricing_missing` — model_id absent from pricing → `cost_usd is None`; emits `UserWarning`.

### `tests/unit/runner/test_cache.py` — `@pytest.mark.fast`

- `make_key` deterministic — same inputs → same hex.
- `make_key` discriminates on every keyed field (one perturbation per field; six tests).
- `set` then `get` round-trips a `ModelResponse` (all fields preserved).
- `get` returns `None` for unknown key.
- Cache directory resolution: `$EVALFORGE_CACHE_DIR` set → uses that; unset → uses `./.cache/evalforge/responses`.
- Context manager closes underlying diskcache (verify the `Cache.close()` is called).

### `tests/integration/test_litellm_real.py` — `@pytest.mark.integration`

Skipped when neither `OPENAI_API_KEY` nor `ANTHROPIC_API_KEY` is set.

```python
@pytest.mark.integration
def test_real_completion() -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        adapter = LiteLLMAdapter("claude-haiku-4-5-20251001")
    elif os.environ.get("OPENAI_API_KEY"):
        adapter = LiteLLMAdapter("gpt-4o-mini")
    else:
        pytest.skip("no API keys")

    response = asyncio.run(adapter.complete("Reply with the single word 'pong'."))
    assert response.text.strip()
    assert response.input_tokens > 0
    assert response.output_tokens > 0
    assert response.cost_usd is not None and response.cost_usd > 0
    assert response.cached is False
```

Uses `asyncio.run` because pytest-asyncio is configured but `@pytest.mark.integration` tests are run on demand and we don't want to pull async fixture setup into integration scope.

---

## 11. Dependencies

No new dependencies. `litellm`, `tenacity`, `diskcache`, `pyyaml` are already in `pyproject.toml`.

---

## 12. Out of Scope

- Streaming responses (eval is non-streaming).
- Tool/function calling (text-to-SQL is a single-turn text-out task).
- Vision/multimodal/audio.
- Auto-detecting pricing from the provider API (manual maintenance).
- Cache invalidation policies — disk grows; `rm -rf .cache/evalforge/` is the supported nuke. A `evict()` method can be added later when needed.
- Token-counting before the call (budget caps).
- Provider-specific knobs (top_p, frequency_penalty, etc.) — add when an experiment demands one.
- Multi-key load balancing.
- Anything beyond a single `complete()` call shape — e.g. `embed()`, `complete_batch()`.

---

## 13. Definition of Done (Phase 3)

- [ ] `uv run pytest -m fast` is green and finishes in < 10s.
- [ ] `uv run pytest -m integration` passes locally with at least one API key; module-level-skips otherwise.
- [ ] `ruff check` and `ruff format --check` clean across `src/evalforge/adapters`, `src/evalforge/runner`, and the new tests.
- [ ] Line+branch coverage on `src/evalforge/adapters/base.py`, `src/evalforge/adapters/litellm_adapter.py`, `src/evalforge/adapters/_pricing.py`, `src/evalforge/adapters/_concurrency.py`, and `src/evalforge/runner/cache.py` ≥ 90%.
- [ ] `from evalforge.adapters import ModelAdapter, ModelResponse, LiteLLMAdapter` works.
- [ ] `from evalforge.runner import ResponseCache` works.
- [ ] `pricing.yaml` is dated and lists at least the models the README plans to evaluate.
- [ ] `.gitignore` includes `.cache/evalforge/`.
- [ ] `CHANGELOG.md` updated in `[Unreleased]`.
- [ ] No file > 1 MB committed.
