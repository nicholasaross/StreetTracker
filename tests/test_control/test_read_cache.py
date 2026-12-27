"""Tests for the panel's read cache, in memory and on disk."""

from __future__ import annotations

import os
import time

from streettracker.control import read_cache


def test_cache_survives_a_restart(tmp_path):
    """The whole point: a second process must not redo the first's work."""
    f = tmp_path / "data.json"
    f.write_text('{"x": 1}', encoding="utf-8")

    calls = []

    def loader():
        calls.append(1)
        return {"parsed": True}

    read_cache.load_cache(tmp_path)
    assert read_cache.by_mtime(f, "t", loader) == {"parsed": True}
    assert read_cache.save_cache() == 1

    # Simulate a restart: fresh in-process cache, same output root.
    read_cache._CACHE.clear()
    assert read_cache.load_cache(tmp_path) == 1
    assert read_cache.by_mtime(f, "t", loader) == {"parsed": True}
    assert len(calls) == 1  # loader NOT called again


def test_a_changed_file_misses_the_persisted_cache(tmp_path):
    """Staleness must be impossible: mtime is part of the key."""
    f = tmp_path / "data.json"
    f.write_text("1", encoding="utf-8")
    read_cache.load_cache(tmp_path)
    read_cache.by_mtime(f, "t", lambda: "first")
    read_cache.save_cache()

    read_cache._CACHE.clear()
    read_cache.load_cache(tmp_path)
    os.utime(f, (time.time() + 10, time.time() + 10))
    assert read_cache.by_mtime(f, "t", lambda: "second") == "second"


def test_save_drops_entries_whose_file_moved_on(tmp_path):
    """Otherwise a re-pulled or deleted session accretes dead keys forever."""
    keep = tmp_path / "keep.json"
    gone = tmp_path / "gone.json"
    keep.write_text("1", encoding="utf-8")
    gone.write_text("1", encoding="utf-8")

    read_cache.load_cache(tmp_path)
    read_cache.by_mtime(keep, "t", lambda: 1)
    read_cache.by_mtime(gone, "t", lambda: 2)
    gone.unlink()

    read_cache._CACHE_DIRTY = True
    assert read_cache.save_cache() == 1


def test_unserialisable_values_are_skipped_not_fatal(tmp_path):
    """A few loaders return dataclasses; they stay in-process rather than
    breaking the save for everything else."""

    class NotJson:
        pass

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text("1", encoding="utf-8")
    b.write_text("1", encoding="utf-8")

    read_cache.load_cache(tmp_path)
    read_cache.by_mtime(a, "t", lambda: {"fine": 1})
    read_cache.by_mtime(b, "t", NotJson)
    assert read_cache.save_cache() == 1  # only the JSON-able one


def test_cache_is_in_process_only_until_a_root_is_set(tmp_path):
    """Library callers and tests get no file written."""
    f = tmp_path / "x.json"
    f.write_text("1", encoding="utf-8")
    read_cache.by_mtime(f, "t", lambda: 1)
    assert read_cache.save_cache() == 0
    assert not (tmp_path / read_cache._CACHE_FILE).exists()


def test_corrupt_cache_file_is_ignored(tmp_path):
    (tmp_path / read_cache._CACHE_FILE).write_text("{not json", encoding="utf-8")
    assert read_cache.load_cache(tmp_path) == 0


def test_save_is_a_noop_when_nothing_changed(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("1", encoding="utf-8")
    read_cache.load_cache(tmp_path)
    read_cache.by_mtime(f, "t", lambda: 1)
    assert read_cache.save_cache() == 1
    assert read_cache.save_cache() == 0  # dirty flag cleared
