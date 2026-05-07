"""Smoke test: the package imports and exposes a version string."""

import pytest


@pytest.mark.fast
def test_package_imports_and_has_version() -> None:
    import evalforge

    assert hasattr(evalforge, "__version__"), "evalforge must expose __version__"
    assert isinstance(evalforge.__version__, str)
    assert evalforge.__version__.count(".") >= 2, (
        f"version must be semver-like, got {evalforge.__version__!r}"
    )
