"""Tests for the inventory of pulled sessions: counts, enrichment badges and
provenance stamps."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from streettracker.control import local_sessions

SESSION = "session_20260526_120000"
_JPEG = b"\xff\xd8\xff\xe0FAKE\xff\xd9"


def _make_session(root: Path, label: str = SESSION, *, n_snaps: int = 3) -> Path:
    d = root / label
    d.mkdir(parents=True)
    records = [
        {"track_id": 1, "class_name": "car", "time_start_unix": 1000.0, "time_end_unix": 1006.0},
        {"track_id": 2, "class_name": "car", "time_start_unix": 1010.0, "time_end_unix": 1020.0},
        {"track_id": 3, "class_name": "person", "time_start_unix": 1005.0, "time_end_unix": 1008.0},
    ]
    (d / f"{label}_data.json").write_text(json.dumps(records))
    (d / f"{label}_meta.json").write_text(
        json.dumps({"session_label": label, "session_start_unix": 990.0, "frame_size": [896, 512]})
    )
    for i in range(1, n_snaps + 1):
        (d / f"vehicle_{i}_main_1.jpg").write_bytes(_JPEG)
    # person crops must NOT be counted as snaps.
    (d / "person_9_main_1.jpg").write_bytes(_JPEG)
    return d


def test_session_info_counts_and_span(tmp_path: Path) -> None:
    d = _make_session(tmp_path, n_snaps=4)
    info = local_sessions.session_info(d)
    assert info.label == SESSION
    assert info.n_tracks == 3
    assert info.n_cars == 2
    assert info.n_persons == 1
    assert info.n_vehicle_snaps == 4  # vehicle main snaps
    assert info.n_person_snaps == 1  # the one person_9_main_1.jpg _make_session writes
    assert info.start_unix == 990.0  # meta wins over first track
    assert info.end_unix == 1020.0
    assert info.duration_s == 30.0
    assert info.finalised is True
    # No enrichment files written yet.
    assert info.has_alpr is False
    assert info.alpr_crop_mode is None
    assert info.alpr_ocr_conf is None
    assert info.n_dvsa_labels == 0
    assert info.has_vehicles is False
    assert info.has_makemodel is False
    assert info.has_colour is False
    assert info.has_people is False


@pytest.mark.parametrize(
    ("processed", "dropped", "share", "slow"),
    [
        (9_200, 800, 0.08, True),  # what the free clocks of 2026-06..12 cost
        (9_700, 300, 0.03, True),
        (99_000, 1_000, 0.01, False),
        (341, 31, 31 / 372, False),  # 37 seconds, and a start alone costs that many
        (900, 100, 0.1, False),
        (900, 101, 101 / 1_001, True),
        (10_000, 0, 0.0, False),
        (10_000, None, None, False),  # recorded before frames were counted
        (0, 0, None, False),
    ],
)
def test_session_info_slow_session(
    tmp_path: Path, processed: int, dropped: int | None, share: float | None, slow: bool
) -> None:
    d = _make_session(tmp_path)
    meta = {"session_label": SESSION, "session_start_unix": 990.0, "frames_processed": processed}
    if dropped is not None:
        meta["frames_dropped"] = dropped
    (d / f"{SESSION}_meta.json").write_text(json.dumps(meta))
    info = local_sessions.session_info(d)
    assert info.missed_share == (None if share is None else pytest.approx(share))
    assert info.slow is slow
    assert info.start_unix == 990.0


def test_session_info_without_a_meta_file(tmp_path: Path) -> None:
    """A pull of the session still being recorded has no _meta.json."""
    d = _make_session(tmp_path)
    (d / f"{SESSION}_meta.json").unlink()
    info = local_sessions.session_info(d)
    assert (info.missed_share, info.slow) == (None, False)
    assert info.start_unix == 1000.0  # the first track's


def test_session_info_alpr_crop_mode_stamp(tmp_path: Path) -> None:
    d = _make_session(tmp_path)
    (d / f"{SESSION}_alpr_by_track.json").write_text("{}")
    # Sidecar without a stamp (pre-2026-07-28 static-filter run):
    # provenance unknown -> treated as needing a fullframe re-run.
    sidecar = d / f"{SESSION}_static_plates.json"
    sidecar.write_text(json.dumps({"spots": [], "n_suspect_reads": 0}))
    assert local_sessions.session_info(d).alpr_crop_mode is None
    # Stamped sidecar (current alpr-run) -> mode surfaces. Bump the
    # mtime explicitly so the by-mtime cache can't serve the first read.
    sidecar.write_text(
        json.dumps(
            {
                "generated_at": "2026-07-28T09:00:00+00:00",
                "crop_mode": "fullframe",
                "spots": [],
                "n_suspect_reads": 0,
            }
        )
    )
    stat = sidecar.stat()
    os.utime(sidecar, (stat.st_atime + 10, stat.st_mtime + 10))
    assert local_sessions.session_info(d).alpr_crop_mode == "fullframe"
    # Fullframe but pre-2026-09-28: the reads carry the old always-~1.0
    # confidence, so the panel flags the session for alpr-rescore.
    assert local_sessions.session_info(d).alpr_ocr_conf is None


def test_session_info_alpr_ocr_conf_stamp(tmp_path: Path) -> None:
    d = _make_session(tmp_path)
    (d / f"{SESSION}_alpr_by_track.json").write_text("{}")
    (d / f"{SESSION}_static_plates.json").write_text(
        json.dumps({"crop_mode": "fullframe", "ocr_conf": "min_char", "spots": []})
    )
    info = local_sessions.session_info(d)
    assert (info.alpr_crop_mode, info.alpr_ocr_conf) == ("fullframe", "min_char")


def test_session_info_enrichment_badges(tmp_path: Path) -> None:
    d = _make_session(tmp_path)
    (d / f"{SESSION}_alpr_by_track.json").write_text("{}")
    (d / f"{SESSION}_dvsa_labels.json").write_text(
        json.dumps({"labels": {"AB12CDE": {}, "XY34ZZZ": {}}})
    )
    (d / f"{SESSION}_vehicles.json").write_text("[]")
    (d / f"{SESSION}_makemodel_by_track.json").write_text("{}")
    (d / f"{SESSION}_colour_by_track.json").write_text('{"tracks": []}')
    (d / f"{SESSION}_people.json").write_text("{}")
    info = local_sessions.session_info(d)
    assert info.has_alpr is True
    assert info.n_dvsa_labels == 2
    assert info.has_vehicles is True
    assert info.has_makemodel is True
    assert info.has_colour is True
    assert info.has_people is True


def test_session_info_events_fallback(tmp_path: Path) -> None:
    """With no data.json, counts come from events.jsonl (torn last line tolerated)."""
    label = "session_20260101_000000"
    d = tmp_path / label
    d.mkdir(parents=True)
    lines = [
        json.dumps(
            {"track_id": 1, "class_name": "car", "time_start_unix": 1.0, "time_end_unix": 2.0}
        ),
        json.dumps(
            {"track_id": 2, "class_name": "person", "time_start_unix": 3.0, "time_end_unix": 4.0}
        ),
        '{"track_id": 3, "class_name": "car"',  # torn tail
    ]
    (d / f"{label}_events.jsonl").write_text("\n".join(lines) + "\n")
    info = local_sessions.session_info(d)
    assert info.n_tracks == 2
    assert info.n_cars == 1
    assert info.finalised is False  # the picker won't offer it to enrich


def test_discover_and_list_sessions_newest_first(tmp_path: Path) -> None:
    _make_session(tmp_path, "session_20260101_000000")
    _make_session(tmp_path, "session_20260201_000000")
    sessions = local_sessions.list_local_sessions(tmp_path)
    assert [s.label for s in sessions] == [
        "session_20260201_000000",
        "session_20260101_000000",
    ]


def test_guard_stamp_is_read_from_the_head_of_a_track_file(tmp_path: Path) -> None:
    rule = {"same_box_iou": 0.9, "min_tracks": 3}
    tracks = [{"track_id": i, "colour": "red", "conf": 0.9} for i in range(2000)]
    path = tmp_path / "s_colour_by_track.json"
    # Written as the classifier commands write it: the stamp first.
    path.write_text(json.dumps({"stationary_guard": rule, "tracks": tracks}, indent=2))
    assert path.stat().st_size > 4096 * 10
    assert local_sessions.guard_stamp(path) == rule


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"tracks": [{"track_id": 1}]}, indent=2),  # made before the guard
        "{",  # torn
        "",
    ],
    ids=["no stamp", "torn", "empty"],
)
def test_a_track_file_without_a_stamp_has_none(tmp_path: Path, content: str) -> None:
    path = tmp_path / "s_colour_by_track.json"
    path.write_text(content)
    assert local_sessions.guard_stamp(path) is None


def test_a_missing_track_file_has_no_stamp(tmp_path: Path) -> None:
    assert local_sessions.guard_stamp(tmp_path / "nope.json") is None
