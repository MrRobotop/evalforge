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
from pydantic import ValidationError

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
        """Return the on-disk directory backing the cache."""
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
        """Return the SHA-256 cache key for the given call signature."""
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
        """Return the cached ``ModelResponse`` for ``key``, or ``None`` on miss."""
        stored = self._cache.get(key)
        if stored is None:
            return None
        try:
            return ModelResponse.model_validate(stored)
        except ValidationError:
            # Schema drift: the stored entry was written by a different
            # ModelResponse shape. Treat as a miss; the caller will refetch
            # and write a fresh entry over the stale one.
            return None

    def set(self, key: str, response: ModelResponse) -> None:
        """Persist ``response`` under ``key``."""
        self._cache.set(key, response.model_dump())

    def close(self) -> None:
        """Close the underlying disk cache handle."""
        self._cache.close()

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
