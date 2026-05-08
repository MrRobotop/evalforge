"""Tests for the disk-backed ResponseCache."""

from __future__ import annotations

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
def test_default_directory_uses_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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


@pytest.mark.fast
def test_get_returns_none_for_stale_cache_entry(tmp_path: Path) -> None:
    # Simulate schema drift: a stored entry from an older ModelResponse
    # shape that doesn't validate against the current model.
    cache = ResponseCache(tmp_path)
    cache._cache.set("stale", {"some": "older shape", "missing": "fields"})
    assert cache.get("stale") is None
    cache.close()
