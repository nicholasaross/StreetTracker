"""The register's and the classifiers' results, joined to a session's tracks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from streettracker.analysis.track_results import (
    best_reads_by_track,
    load_by_track,
    load_dvsa_labels,
)
from streettracker.common.fileio import JsonFile


def test_rows_by_plate_and_by_track(tmp_path: Path) -> None:
    labels = JsonFile(tmp_path / "labels.json")
    labels.write_text(json.dumps({"labels": {"AB12CDE": {"make": "FORD", "track_ids": [1]}}}))
    assert load_dvsa_labels(labels) == {"AB12CDE": {"make": "FORD", "track_ids": [1]}}

    rows = [{"track_id": 1, "colour": "red"}, {"track_id": "2", "colour": None}, {"colour": "blue"}]
    by_track = JsonFile(tmp_path / "by_track.json")
    by_track.write_text(json.dumps({"tracks": rows}))
    assert load_by_track(by_track) == {1: rows[0], 2: rows[1]}


def test_best_reads_leaves_out_the_tracks_with_none(tmp_path: Path) -> None:
    rollup = JsonFile(tmp_path / "rollup.json")
    best = {"track_id": 1, "ocr_text": "AB12CDE"}
    tracks = [{"track_id": 1, "best_preferred": best}, {"track_id": 2, "best_preferred": None}]
    rollup.write({"tracks": [*tracks, {"track_id": 3}]})
    assert best_reads_by_track(rollup) == {1: best}


@pytest.mark.parametrize(
    "left", [None, b"", b'{"labels": {"AB1', b"\x00" * 64, b"[]", b"{}", b'{"labels": ["AB12CDE"]}']
)
def test_a_damaged_file_says_nothing(tmp_path: Path, left: bytes | None) -> None:
    path = JsonFile(tmp_path / "results.json")
    if left is not None:
        path.write_bytes(left)
    assert load_dvsa_labels(path) == {}
    assert load_by_track(path) == {}
    assert best_reads_by_track(path) == {}
