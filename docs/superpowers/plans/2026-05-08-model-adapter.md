# Model Adapter Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A unified async `ModelAdapter` interface (concrete: `LiteLLMAdapter`) that calls any model via litellm with disk-backed caching, per-provider concurrency caps, tenacity retry on transient errors only, and per-model dollar-cost tracking from a hand-maintained `pricing.yaml`.

**Architecture:** Two pure modules under `src/evalforge/adapters/` (ABC + concrete + private pricing/concurrency helpers + a YAML data file) plus a `src/evalforge/runner/cache.py` `ResponseCache` wrapping `diskcache.Cache`. The adapter composes those primitives in a fixed call order: cache lookup → semaphore → retry-wrapped `litellm.acompletion` → cost compute → cache write.

**Tech Stack:** Python 3.11+, Pydantic v2, litellm, tenacity, diskcache, pyyaml, pytest, pytest-asyncio. No new deps.

**Reference spec:** `docs/superpowers/specs/2026-05-08-model-adapter-design.md`.

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `.gitignore` | modify | Add `.cache/evalforge/` |
| `src/evalforge/adapters/__init__.py` | modify | Re-export `ModelAdapter`, `ModelResponse`, `LiteLLMAdapter` |
| `src/evalforge/adapters/base.py` | create | `ModelResponse` (frozen Pydantic) + `ModelAdapter` ABC |
| `src/evalforge/adapters/litellm_adapter.py` | create | `LiteLLMAdapter` |
| `src/evalforge/adapters/pricing.yaml` | create | Per-model $/1M-tokens table; dated |
| `src/evalforge/adapters/_pricing.py` | create | `load_pricing`, `compute_cost`, `_reset_warned_for_tests` |
| `src/evalforge/adapters/_concurrency.py` | create | `provider_for`, `semaphore_for`, `_reset_for_tests` |
| `src/evalforge/runner/__init__.py` | modify | Re-export `ResponseCache` |
| `src/evalforge/runner/cache.py` | create | `ResponseCache` |
| `tests/unit/adapters/__init__.py` | create | Package marker |
| `tests/unit/adapters/test_response.py` | create | `ModelResponse` round-trip + frozen |
| `tests/unit/adapters/test_pricing.py` | create | `compute_cost` + warn-once |
| `tests/unit/adapters/test_concurrency.py` | create | `provider_for` + semaphore registry + concurrency cap |
| `tests/unit/adapters/test_litellm_adapter.py` | create | All adapter behavior with monkeypatched `litellm.acompletion` |
| `tests/unit/runner/__init__.py` | create | Package marker |
| `tests/unit/runner/test_cache.py` | create | `ResponseCache.make_key` + get/set + dir resolution + close |
| `tests/integration/test_litellm_real.py` | create | One real API call; skipped without keys |
| `CHANGELOG.md` | modify | Append `[Unreleased]` entry |

Build order: scaffolding → primitives (response, pricing, concurrency, cache) → adapter behavior (happy path, cache hit, retry, non-retry, cost edge) → re-exports → integration → polish.

---

## Task 1: `.gitignore` + test package markers

**Files:**
- Modify: `.gitignore`
- Create: `tests/unit/adapters/__init__.py`
- Create: `tests/unit/runner/__init__.py`

- [ ] **Step 1: Add `.cache/evalforge/` to `.gitignore`**

Open `.gitignore` and append (one line):

```
.cache/evalforge/
```

- [ ] **Step 2: Create the empty package markers**

Create each as **empty** files:
- `tests/unit/adapters/__init__.py`
- `tests/unit/runner/__init__.py`

- [ ] **Step 3: Verify baseline still green**

Run: `uv run pytest -m fast -q`
Expected: `70 passed` (Phase 1+2 unchanged).

- [ ] **Step 4: Commit**

```bash
git add .gitignore tests/unit/adapters/__init__.py tests/unit/runner/__init__.py
git commit -m "chore: add .cache/evalforge to gitignore and Phase-3 test package markers"
```

---

## Task 2: `ModelResponse` + `ModelAdapter` ABC + tests

**Files:**
- Create: `src/evalforge/adapters/base.py`
- Create: `tests/unit/adapters/test_response.py`

- [ ] **Step 1: Write the failing test**

Create `tests/unit/adapters/test_response.py`:

```python
"""Unit tests for ModelResponse and ModelAdapter."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from evalforge.adapters.base import ModelAdapter, ModelResponse


def _response(**overrides: object) -> ModelResponse:
    defaults: dict[str, object] = {
        "text": "hello",
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.000_006,
        "latency_ms": 12.5,
        "model_id": "gpt-4o-mini",
    }
    defaults.update(overrides)
    return ModelResponse(**defaults)


@pytest.mark.fast
def test_model_response_round_trip() -> None:
    r = _response(raw={"id": "abc", "n": 1})
    again = ModelResponse.model_validate(r.model_dump())
    assert again == r


@pytest.mark.fast
def test_model_response_defaults() -> None:
    r = _response()
    assert r.cached is False
    assert r.raw == {}


@pytest.mark.fast
def test_model_response_is_frozen() -> None:
    r = _response()
    with pytest.raises(ValidationError):
        r.text = "mutated"  # type: ignore[misc]


@pytest.mark.fast
def test_model_response_cost_can_be_none() -> None:
    r = _response(cost_usd=None)
    assert r.cost_usd is None


@pytest.mark.fast
def test_model_adapter_is_abstract() -> None:
    assert inspect.isabstract(ModelAdapter)
    with pytest.raises(TypeError):
        ModelAdapter()  # type: ignore[abstract]


@pytest.mark.fast
def test_model_adapter_complete_is_abstractmethod() -> None:
    assert "complete" in ModelAdapter.__abstractmethods__
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/unit/adapters/test_response.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.adapters.base'`.

- [ ] **Step 3: Write the minimal implementation**

Create `src/evalforge/adapters/base.py`:

```python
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
    ) -> ModelResponse: ...
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_response.py -q`
Expected: `6 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/adapters/base.py tests/unit/adapters/test_response.py
git commit -m "feat(adapters): add ModelResponse and ModelAdapter ABC"
```

---

## Task 3: `pricing.yaml`

**Files:**
- Create: `src/evalforge/adapters/pricing.yaml`

- [ ] **Step 1: Write the file**

Create `src/evalforge/adapters/pricing.yaml`:

```yaml
# evalforge model pricing — $ per 1M tokens
# Last updated: 2026-05-08
# Maintainer: keep in sync with provider pricing pages.
#
# Models without an entry here yield cost_usd=None on the response and a
# one-time UserWarning. Local models are listed at $0/M with the comment
# "local" so the runner still reports token counts uniformly.

gpt-4o-mini: {input: 0.150, output: 0.600}
gpt-4o:      {input: 2.500, output: 10.000}

claude-haiku-4-5-20251001: {input: 1.000, output: 5.000}
claude-sonnet-4-6:         {input: 3.000, output: 15.000}
claude-opus-4-7:           {input: 15.000, output: 75.000}

groq/llama-3.3-70b-versatile: {input: 0.590, output: 0.790}

# local
ollama/qwen2.5-coder:32b: {input: 0.0, output: 0.0}
```

- [ ] **Step 2: Verify it parses**

Run:
```bash
uv run python -c "import yaml, pathlib; d = yaml.safe_load(pathlib.Path('src/evalforge/adapters/pricing.yaml').read_text()); print(sorted(d.keys()))"
```
Expected: prints a sorted list of model_ids including `gpt-4o-mini` and `claude-haiku-4-5-20251001`.

- [ ] **Step 3: Commit**

```bash
git add src/evalforge/adapters/pricing.yaml
git commit -m "feat(adapters): seed pricing.yaml with current Claude/OpenAI/Groq/Ollama models"
```

---

## Task 4: `_pricing.py` — `compute_cost` + warn-once + tests

**Files:**
- Create: `src/evalforge/adapters/_pricing.py`
- Create: `tests/unit/adapters/test_pricing.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/adapters/test_pricing.py`:

```python
"""Tests for the private pricing helper."""

from __future__ import annotations

import pytest

from evalforge.adapters._pricing import (
    _reset_warned_for_tests,
    compute_cost,
    load_pricing,
)


@pytest.fixture(autouse=True)
def _reset() -> None:
    _reset_warned_for_tests()


@pytest.mark.fast
def test_load_pricing_returns_dict_with_known_model() -> None:
    pricing = load_pricing()
    assert "gpt-4o-mini" in pricing
    assert pricing["gpt-4o-mini"]["input"] == pytest.approx(0.150)
    assert pricing["gpt-4o-mini"]["output"] == pytest.approx(0.600)


@pytest.mark.fast
def test_compute_cost_known_model() -> None:
    cost = compute_cost("gpt-4o-mini", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.150 + 0.600)


@pytest.mark.fast
def test_compute_cost_zero_priced_local_model() -> None:
    cost = compute_cost("ollama/qwen2.5-coder:32b", 5000, 5000)
    assert cost == 0.0


@pytest.mark.fast
def test_compute_cost_unknown_model_returns_none_with_one_warning() -> None:
    with pytest.warns(UserWarning, match="no pricing entry"):
        first = compute_cost("model-that-does-not-exist", 100, 100)
    assert first is None

    # Second call with the same model_id must not warn again.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning becomes an exception
        second = compute_cost("model-that-does-not-exist", 100, 100)
    assert second is None


@pytest.mark.fast
def test_compute_cost_partial_token_counts() -> None:
    # 250k input @ $0.150/M = $0.0375; 750k output @ $0.600/M = $0.450
    cost = compute_cost("gpt-4o-mini", 250_000, 750_000)
    assert cost == pytest.approx(0.0375 + 0.450)
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_pricing.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.adapters._pricing'`.

- [ ] **Step 3: Write `_pricing.py`**

Create `src/evalforge/adapters/_pricing.py`:

```python
"""Private pricing lookup and cost computation.

The pricing table is loaded once from ``pricing.yaml`` (sibling file) and
cached for the process lifetime. Cost is computed from token counts and the
table's input/output dollar-per-million-tokens entries. Models with no entry
yield ``None`` and a one-time ``UserWarning`` per model_id.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path

import yaml

_PRICING_FILE = Path(__file__).parent / "pricing.yaml"
_warned: set[str] = set()


@lru_cache(maxsize=1)
def load_pricing() -> dict[str, dict[str, float]]:
    """Return ``{model_id: {'input': float, 'output': float}}``."""
    raw = yaml.safe_load(_PRICING_FILE.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{_PRICING_FILE} did not parse to a dict")
    return raw


def compute_cost(
    model_id: str, input_tokens: int, output_tokens: int
) -> float | None:
    """Return USD cost or ``None`` if model_id is not priced.

    Emits a one-time ``UserWarning`` per missing model_id.
    """
    pricing = load_pricing()
    entry = pricing.get(model_id)
    if entry is None:
        if model_id not in _warned:
            _warned.add(model_id)
            warnings.warn(
                f"no pricing entry for {model_id!r}; cost_usd will be None. "
                "Update src/evalforge/adapters/pricing.yaml.",
                stacklevel=2,
            )
        return None
    return (input_tokens / 1_000_000) * entry["input"] + (
        output_tokens / 1_000_000
    ) * entry["output"]


def _reset_warned_for_tests() -> None:
    """Test helper: clear the warn-once state between tests."""
    _warned.clear()
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_pricing.py -q`
Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/adapters/_pricing.py tests/unit/adapters/test_pricing.py
git commit -m "feat(adapters): add _pricing.compute_cost with warn-once on missing entries"
```

---

## Task 5: `_concurrency.py` — `provider_for` + `semaphore_for` + tests

**Files:**
- Create: `src/evalforge/adapters/_concurrency.py`
- Create: `tests/unit/adapters/test_concurrency.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/adapters/test_concurrency.py`:

```python
"""Tests for provider detection and the semaphore registry."""

from __future__ import annotations

import asyncio

import pytest

from evalforge.adapters._concurrency import (
    _DEFAULT_LIMITS,
    _reset_for_tests,
    provider_for,
    semaphore_for,
)


@pytest.fixture(autouse=True)
def _reset() -> None:
    _reset_for_tests()


@pytest.mark.fast
@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("gpt-4o-mini", "openai"),
        ("gpt-4o", "openai"),
        ("o1-preview", "openai"),
        ("o3-mini", "openai"),
        ("claude-sonnet-4-6", "anthropic"),
        ("claude-haiku-4-5-20251001", "anthropic"),
        ("groq/llama-3.3-70b-versatile", "groq"),
        ("ollama/qwen2.5-coder:32b", "ollama"),
        ("totally-novel-model", "unknown"),
    ],
)
def test_provider_for(model_id: str, expected: str) -> None:
    assert provider_for(model_id) == expected


@pytest.mark.fast
def test_semaphore_for_returns_singleton_per_provider() -> None:
    a = semaphore_for("openai")
    b = semaphore_for("openai")
    assert a is b


@pytest.mark.fast
def test_semaphore_for_uses_default_limit() -> None:
    sem = semaphore_for("openai")
    # Internal: asyncio.Semaphore exposes _value publicly via repr.
    assert sem._value == _DEFAULT_LIMITS["openai"]  # type: ignore[attr-defined]


@pytest.mark.fast
def test_semaphore_for_override_replaces_registry_entry() -> None:
    first = semaphore_for("openai")
    second = semaphore_for("openai", override=2)
    assert second is not first
    assert second._value == 2  # type: ignore[attr-defined]
    third = semaphore_for("openai")
    assert third is second  # subsequent default-call returns the override-2 sem


@pytest.mark.fast
def test_concurrency_cap_actually_caps_in_flight() -> None:
    semaphore_for("openai", override=2)
    peak = 0
    in_flight = 0

    async def task() -> None:
        nonlocal peak, in_flight
        async with semaphore_for("openai"):
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1

    async def run_all() -> None:
        await asyncio.gather(*[task() for _ in range(5)])

    asyncio.run(run_all())
    assert peak == 2, f"expected peak in-flight 2, got {peak}"
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_concurrency.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.adapters._concurrency'`.

- [ ] **Step 3: Write `_concurrency.py`**

Create `src/evalforge/adapters/_concurrency.py`:

```python
"""Provider detection from model_id and a per-provider semaphore registry.

The registry is module-level so multiple ``LiteLLMAdapter`` instances for
the same provider share one rate-limit budget. ``override`` replaces the
registry entry; "last override wins" is intentional — there is one limit
per provider, period.
"""

from __future__ import annotations

import asyncio

_DEFAULT_LIMITS: dict[str, int] = {
    "openai": 8,
    "anthropic": 4,
    "groq": 8,
    "ollama": 2,
    "unknown": 4,
}

_semaphores: dict[str, asyncio.Semaphore] = {}


def provider_for(model_id: str) -> str:
    """Map a model_id to a coarse provider name used for semaphore keying."""
    if "/" in model_id:
        return model_id.split("/", 1)[0]
    if model_id.startswith(("gpt-", "o1-", "o3-", "o4-")):
        return "openai"
    if model_id.startswith("claude-"):
        return "anthropic"
    return "unknown"


def semaphore_for(
    provider: str, override: int | None = None
) -> asyncio.Semaphore:
    """Return the registry entry for ``provider``, creating it on first use.

    If ``override`` is given, replace the registry entry with a fresh
    ``asyncio.Semaphore(override)``. Subsequent default-only calls return
    the overridden semaphore.
    """
    if override is not None:
        sem = asyncio.Semaphore(override)
        _semaphores[provider] = sem
        return sem
    if provider not in _semaphores:
        limit = _DEFAULT_LIMITS.get(provider, _DEFAULT_LIMITS["unknown"])
        _semaphores[provider] = asyncio.Semaphore(limit)
    return _semaphores[provider]


def _reset_for_tests() -> None:
    """Test helper: clear the semaphore registry."""
    _semaphores.clear()
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_concurrency.py -q`
Expected: `13 passed` (9 parametrized + 4 standalone).

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/adapters/_concurrency.py tests/unit/adapters/test_concurrency.py
git commit -m "feat(adapters): add provider_for and per-provider semaphore registry"
```

---

## Task 6: `ResponseCache` — `make_key`, `get`, `set`, `close`

**Files:**
- Create: `src/evalforge/runner/cache.py`
- Create: `tests/unit/runner/test_cache.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/runner/test_cache.py`:

```python
"""Tests for the disk-backed ResponseCache."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from evalforge.adapters.base import ModelResponse
from evalforge.runner.cache import ResponseCache


def _response() -> ModelResponse:
    return ModelResponse(
        text="hello",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.000_006,
        latency_ms=12.5,
        model_id="gpt-4o-mini",
        raw={"id": "abc"},
    )


def _all_args() -> dict[str, object]:
    return {
        "model_id": "gpt-4o-mini",
        "system": "You are an SQL assistant.",
        "prompt": "Count users",
        "temperature": 0.0,
        "max_tokens": 1024,
        "seed": 42,
    }


@pytest.mark.fast
def test_make_key_is_deterministic() -> None:
    a = ResponseCache.make_key(**_all_args())
    b = ResponseCache.make_key(**_all_args())
    assert a == b
    assert len(a) == 64  # sha256 hex


@pytest.mark.fast
@pytest.mark.parametrize(
    "field,new_value",
    [
        ("model_id", "gpt-4o"),
        ("system", "different system"),
        ("prompt", "different prompt"),
        ("temperature", 0.7),
        ("max_tokens", 2048),
        ("seed", 99),
    ],
)
def test_make_key_discriminates_on_each_field(field: str, new_value: object) -> None:
    base = ResponseCache.make_key(**_all_args())
    perturbed_args = {**_all_args(), field: new_value}
    perturbed = ResponseCache.make_key(**perturbed_args)
    assert base != perturbed


@pytest.mark.fast
def test_make_key_treats_system_none_as_distinct_from_empty_string() -> None:
    a = ResponseCache.make_key(**{**_all_args(), "system": None})
    b = ResponseCache.make_key(**{**_all_args(), "system": ""})
    assert a != b


@pytest.mark.fast
def test_set_then_get_round_trips_response(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    key = ResponseCache.make_key(**_all_args())
    original = _response()
    cache.set(key, original)
    retrieved = cache.get(key)
    cache.close()
    assert retrieved == original


@pytest.mark.fast
def test_get_returns_none_for_missing_key(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    assert cache.get("does-not-exist") is None
    cache.close()


@pytest.mark.fast
def test_default_directory_uses_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALFORGE_CACHE_DIR", str(tmp_path / "envcache"))
    cache = ResponseCache()
    assert Path(cache.directory) == (tmp_path / "envcache").resolve()
    cache.close()


@pytest.mark.fast
def test_default_directory_falls_back_to_project_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EVALFORGE_CACHE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    cache = ResponseCache()
    expected = (tmp_path / ".cache" / "evalforge" / "responses").resolve()
    assert Path(cache.directory) == expected
    cache.close()


@pytest.mark.fast
def test_context_manager_closes(tmp_path: Path) -> None:
    with ResponseCache(tmp_path) as cache:
        cache.set("k", _response())
    # After __exit__, calling get on a closed cache should fail OR return
    # None depending on diskcache's behavior. We just verify __exit__ ran
    # without raising and that re-opening sees the persisted entry.
    with ResponseCache(tmp_path) as cache2:
        assert cache2.get("k") == _response()
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/runner/test_cache.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.runner.cache'`.

- [ ] **Step 3: Write `cache.py`**

Create `src/evalforge/runner/cache.py`:

```python
"""Disk-backed response cache.

Wraps ``diskcache.Cache`` with a uniform key derivation and Pydantic
serialization. The cache key is a sha256 hex digest over a sorted-key JSON
dump of the request shape, so two callers using identical arguments hit
the same entry regardless of dict-iteration order.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from diskcache import Cache

from evalforge.adapters.base import ModelResponse


def _default_directory() -> Path:
    explicit = os.environ.get("EVALFORGE_CACHE_DIR")
    if explicit:
        return Path(explicit).resolve()
    return (Path.cwd() / ".cache" / "evalforge" / "responses").resolve()


class ResponseCache:
    """Disk-backed cache of ``ModelResponse`` keyed by request shape."""

    def __init__(self, directory: Path | str | None = None) -> None:
        self._dir = Path(directory).resolve() if directory else _default_directory()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._cache: Cache = Cache(str(self._dir))

    @property
    def directory(self) -> Path:
        return self._dir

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
        payload: dict[str, Any] = {
            "model_id": model_id,
            "system": system,
            "prompt": prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> ModelResponse | None:
        stored = self._cache.get(key)
        if stored is None:
            return None
        return ModelResponse.model_validate(stored)

    def set(self, key: str, response: ModelResponse) -> None:
        self._cache.set(key, response.model_dump())

    def close(self) -> None:
        self._cache.close()

    def __enter__(self) -> "ResponseCache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/runner/test_cache.py -q`
Expected: `13 passed` (1 deterministic + 6 parametrized + 1 None-vs-empty + 1 round-trip + 1 missing + 2 dir-resolution + 1 context manager).

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/runner/cache.py tests/unit/runner/test_cache.py
git commit -m "feat(runner): add ResponseCache wrapping diskcache with sha256 key derivation"
```

---

## Task 7: `LiteLLMAdapter` happy path + messages translation

**Files:**
- Create: `src/evalforge/adapters/litellm_adapter.py`
- Create: `tests/unit/adapters/test_litellm_adapter.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/unit/adapters/test_litellm_adapter.py`:

```python
"""Unit tests for LiteLLMAdapter (no real network).

The litellm.acompletion call is monkeypatched with a stub that records its
kwargs and returns a small object mimicking litellm's response shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_litellm_adapter.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'evalforge.adapters.litellm_adapter'`.

- [ ] **Step 3: Write the adapter**

Create `src/evalforge/adapters/litellm_adapter.py`:

```python
"""Concrete ``ModelAdapter`` backed by litellm's async completion API."""

from __future__ import annotations

import time
from typing import Any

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
from evalforge.runner.cache import ResponseCache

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
        self._cache = cache if cache is not None else ResponseCache()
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
        key = ResponseCache.make_key(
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
            pass
    return {}
```

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_litellm_adapter.py -q`
Expected: `4 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/evalforge/adapters/litellm_adapter.py tests/unit/adapters/test_litellm_adapter.py
git commit -m "feat(adapters): add LiteLLMAdapter happy path with messages translation"
```

---

## Task 8: Adapter cache hit

**Files:**
- Modify: `tests/unit/adapters/test_litellm_adapter.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/unit/adapters/test_litellm_adapter.py`:

```python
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
    stub = _AcompletionStub(
        responses=[_ok_response(text="first"), _ok_response(text="second")]
    )
    monkeypatch.setattr("litellm.acompletion", stub)

    adapter = LiteLLMAdapter("gpt-4o-mini", cache=tmp_cache)

    a = await adapter.complete("ping")
    b = await adapter.complete("ping", temperature=0.7)  # different temp

    assert len(stub.calls) == 2
    assert a.text == "first"
    assert b.text == "second"
    assert b.cached is False
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_litellm_adapter.py -q`
Expected: `6 passed` (the two new tests should already pass — Task 7's adapter implements both cache-hit and cache-miss paths).

- [ ] **Step 3: Commit**

```bash
git add tests/unit/adapters/test_litellm_adapter.py
git commit -m "test(adapters): cover cache-hit and cache-miss-on-differing-fields paths"
```

---

## Task 9: Adapter retry on transient errors

**Files:**
- Modify: `tests/unit/adapters/test_litellm_adapter.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/unit/adapters/test_litellm_adapter.py`:

```python
import litellm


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
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_litellm_adapter.py -q`
Expected: `7 passed` (the retry test passes because Task 7 already wrapped `_retrying_acompletion` with tenacity).

If the test hangs or runs longer than ~5 seconds, the `tenacity.nap.time.sleep` patch isn't intercepting tenacity's wait. In that case patch `asyncio.sleep` only and verify `tenacity.AsyncRetrying` uses asyncio's sleep under the hood by checking total elapsed in the test.

- [ ] **Step 3: Commit**

```bash
git add tests/unit/adapters/test_litellm_adapter.py
git commit -m "test(adapters): cover tenacity retry on transient errors"
```

---

## Task 10: Adapter — non-retryable errors propagate

**Files:**
- Modify: `tests/unit/adapters/test_litellm_adapter.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/unit/adapters/test_litellm_adapter.py`:

```python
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
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_litellm_adapter.py -q`
Expected: `9 passed` (both tests pass without code changes — tenacity's `retry_if_exception_type` only retries the `_RETRYABLE` tuple, and the cache write happens after success).

- [ ] **Step 3: Commit**

```bash
git add tests/unit/adapters/test_litellm_adapter.py
git commit -m "test(adapters): cover non-retryable error propagation and no-cache-on-error"
```

---

## Task 11: Adapter cost computation + missing pricing

**Files:**
- Modify: `tests/unit/adapters/test_litellm_adapter.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/unit/adapters/test_litellm_adapter.py`:

```python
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
```

- [ ] **Step 2: Run the tests**

Run: `uv run pytest tests/unit/adapters/test_litellm_adapter.py -q`
Expected: `11 passed`.

- [ ] **Step 3: Commit**

```bash
git add tests/unit/adapters/test_litellm_adapter.py
git commit -m "test(adapters): cover cost matches compute_cost; cost None on missing pricing"
```

---

## Task 12: Re-export public API from `evalforge.adapters` and `evalforge.runner`

**Files:**
- Modify: `src/evalforge/adapters/__init__.py`
- Modify: `src/evalforge/runner/__init__.py`

- [ ] **Step 1: Replace `adapters/__init__.py`**

Open `src/evalforge/adapters/__init__.py` and replace contents with:

```python
"""Async model adapters (closed-source SaaS, open-weights, and local)."""

from evalforge.adapters.base import ModelAdapter, ModelResponse
from evalforge.adapters.litellm_adapter import LiteLLMAdapter

__all__ = [
    "LiteLLMAdapter",
    "ModelAdapter",
    "ModelResponse",
]
```

- [ ] **Step 2: Replace `runner/__init__.py`**

Open `src/evalforge/runner/__init__.py` and replace contents with:

```python
"""Eval orchestration primitives: response cache (now), runner (later phases)."""

from evalforge.runner.cache import ResponseCache

__all__ = ["ResponseCache"]
```

- [ ] **Step 3: Verify imports**

Run:
```bash
uv run python -c "from evalforge.adapters import LiteLLMAdapter, ModelAdapter, ModelResponse; from evalforge.runner import ResponseCache; print('ok')"
```
Expected: prints `ok`.

Run: `uv run pytest -m fast -q`
Expected: 70 (Phase 1+2) + 6 (response) + 5 (pricing) + 13 (concurrency) + 13 (cache) + 11 (adapter) = `118 passed`.

- [ ] **Step 4: Commit**

```bash
git add src/evalforge/adapters/__init__.py src/evalforge/runner/__init__.py
git commit -m "feat(adapters,runner): re-export public API from package inits"
```

---

## Task 13: Integration test (real API call, skipped without keys)

**Files:**
- Create: `tests/integration/test_litellm_real.py`

- [ ] **Step 1: Write the test**

Create `tests/integration/test_litellm_real.py`:

```python
"""Integration smoke test: one real model call.

Skipped when neither OPENAI_API_KEY nor ANTHROPIC_API_KEY is set. Uses a
cheap model and a near-zero output budget to keep cost trivial. Run with:

    uv run pytest -m integration tests/integration/test_litellm_real.py
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from evalforge.adapters.litellm_adapter import LiteLLMAdapter
from evalforge.runner.cache import ResponseCache


_HAS_ANTHROPIC = bool(os.environ.get("ANTHROPIC_API_KEY"))
_HAS_OPENAI = bool(os.environ.get("OPENAI_API_KEY"))


@pytest.mark.integration
@pytest.mark.skipif(
    not (_HAS_ANTHROPIC or _HAS_OPENAI),
    reason="no model API keys present",
)
def test_real_completion(tmp_path: Path) -> None:
    if _HAS_ANTHROPIC:
        model_id = "claude-haiku-4-5-20251001"
    else:
        model_id = "gpt-4o-mini"

    cache = ResponseCache(tmp_path)  # isolated per test run
    adapter = LiteLLMAdapter(model_id, cache=cache)

    response = asyncio.run(
        adapter.complete(
            "Reply with the single word 'pong' and nothing else.",
            max_tokens=8,
        )
    )

    assert response.text.strip()
    assert response.input_tokens > 0
    assert response.output_tokens > 0
    assert response.cost_usd is not None and response.cost_usd > 0
    assert response.cached is False
    cache.close()
```

- [ ] **Step 2: Verify it doesn't run in the fast suite**

Run: `uv run pytest -m fast -q`
Expected: still `118 passed` — `tests/integration` is excluded by the default selection (`-m 'fast and not integration'`).

- [ ] **Step 3: Verify the integration test is collected and skips cleanly**

Run: `uv run pytest -m integration tests/integration/test_litellm_real.py -q`
Expected: `1 skipped` if no API keys are set in the environment; `1 passed` otherwise.

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_litellm_real.py
git commit -m "test(adapters): real-API integration test skipped without keys"
```

---

## Task 14: Coverage gate, ruff polish, CHANGELOG entry

**Files:**
- Modify: `CHANGELOG.md`

- [ ] **Step 1: Run ruff format + check**

Run:
```bash
uv run ruff format src/evalforge/adapters src/evalforge/runner tests/unit/adapters tests/unit/runner tests/integration
uv run ruff check src/evalforge/adapters src/evalforge/runner tests/unit/adapters tests/unit/runner tests/integration
```
Expected: format reports no changes; check reports `All checks passed!`. Fix any issues in place and re-run until clean.

- [ ] **Step 2: Verify coverage**

Run:
```bash
uv run pytest -m fast \
  --cov=src/evalforge/adapters \
  --cov=src/evalforge/runner \
  --cov-report=term-missing \
  tests/unit/adapters tests/unit/runner
```
Expected: line+branch coverage on each of `base.py`, `litellm_adapter.py`, `_pricing.py`, `_concurrency.py`, and `runner/cache.py` ≥ 90%. Add targeted tests for any uncovered reachable branches; document defensive paths in the commit message if any remain uncovered.

- [ ] **Step 3: Append CHANGELOG entry**

Open `CHANGELOG.md` and append to the existing `## [Unreleased]` block:

Below `### Added`:

```markdown
- Phase 3 — Model adapter layer: `ModelAdapter` ABC + `ModelResponse` Pydantic model, `LiteLLMAdapter` (cache lookup → per-provider semaphore → tenacity-retried `litellm.acompletion` → cost compute → cache write), `_pricing` helper with warn-once on missing entries, `_concurrency` provider+semaphore registry, and `ResponseCache` wrapping diskcache.
- `pricing.yaml` seeded with current Claude/OpenAI/Groq/Ollama models; dated 2026-05-08.
- Real-API integration test in `tests/integration/test_litellm_real.py` (skipped without API keys).
```

There is no new `### Dependencies` line for Phase 3 (no new deps added).

- [ ] **Step 4: Final full-suite check**

Run: `uv run pytest -m fast -q`
Expected: `118 passed` in well under 10s.

- [ ] **Step 5: Commit**

```bash
git add CHANGELOG.md
git commit -m "docs: changelog entry for Phase-3 model adapter layer"
```

---

## Verification

Before marking this plan complete:

- [ ] `uv run pytest -m fast -q` is green and finishes in < 10s.
- [ ] `uv run pytest -m integration -q` passes locally with at least one API key; module-level-skips otherwise.
- [ ] `uv run ruff check src tests` is clean.
- [ ] `uv run ruff format --check src tests` is clean.
- [ ] Line+branch coverage ≥ 90% on `base.py`, `litellm_adapter.py`, `_pricing.py`, `_concurrency.py`, `runner/cache.py`.
- [ ] `from evalforge.adapters import LiteLLMAdapter, ModelAdapter, ModelResponse` works.
- [ ] `from evalforge.runner import ResponseCache` works.
- [ ] `pricing.yaml` is dated and includes the models the README plans to evaluate.
- [ ] `.gitignore` includes `.cache/evalforge/`.
- [ ] `git log --oneline` shows tidy Conventional Commits, one per task.

---

## Self-Review (against the spec)

- **Spec §3 file layout:** All files mapped. ✓
- **Spec §4 ModelResponse:** Task 2 implements every field + frozen + defaults. ✓
- **Spec §5 ModelAdapter ABC:** Task 2. ✓
- **Spec §6 LiteLLMAdapter behavior steps 1–11:** Task 7 (1, 3–10), Task 8 (2 cache lookup), Task 9 (4 retry), Task 10 (4 non-retry exception filter), Task 11 (8 cost compute). All steps covered.
- **Spec §6 concurrency limits & overrides:** Task 5 (registry); Task 7 wires overrides on construction. The "two adapters override the same provider — last wins" behavior is implicitly tested by Task 5's override-replaces-registry test.
- **Spec §7 _pricing.py:** Task 4. Module-level `_warned`, `_reset_warned_for_tests`, `compute_cost`, `load_pricing` all present.
- **Spec §8 _concurrency.py:** Task 5. `provider_for`, `semaphore_for`, `_reset_for_tests`, default limits.
- **Spec §9 ResponseCache:** Task 6. `make_key` (static), `get`, `set`, `close`, context manager, env-var dir resolution.
- **Spec §10 test plan:** Tasks 2 (response), 4 (pricing), 5 (concurrency), 6 (cache), 7–11 (adapter behavior), 13 (integration). All bullet items mapped.
- **Spec §11 dependencies:** No new deps; Task 14 verifies.
- **Spec §13 DoD:** Task 14.
- **Placeholder scan:** No "TBD" / "implement later" / "fill in details". Every step has either complete code or an exact command + expected output.
- **Type consistency:** `ModelResponse`, `ModelAdapter`, `LiteLLMAdapter`, `ResponseCache`, `compute_cost`, `provider_for`, `semaphore_for`, `_reset_for_tests`, `_reset_warned_for_tests`, `_AcompletionStub`, `_ok_response`, `_StubResponse` — names and signatures match across tasks.
