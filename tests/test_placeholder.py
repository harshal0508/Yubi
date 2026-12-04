"""Placeholder smoke test for Phase 0 setup."""

import bondengine


def test_package_version() -> None:
    """Verify the bondengine package imports and exposes a version string."""
    assert isinstance(bondengine.__version__, str)
    assert len(bondengine.__version__) > 0
