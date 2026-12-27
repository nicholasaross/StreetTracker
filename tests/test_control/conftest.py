"""Fixtures of the panel's tests."""

from __future__ import annotations

import pytest

from streettracker.control import read_cache


@pytest.fixture(autouse=True)
def _isolate_cache():
    """Each test starts from a clean, non-persisting cache."""
    read_cache._CACHE.clear()
    read_cache._CACHE_PATH = None
    read_cache._CACHE_DIRTY = False
    yield
    read_cache._CACHE.clear()
    read_cache._CACHE_PATH = None
    read_cache._CACHE_DIRTY = False
