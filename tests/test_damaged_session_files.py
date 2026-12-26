"""What each command makes of a session file that is missing or half-written.

A power cut, a full disk or a killed copy can leave any of a session's files
missing, empty, cut short or filled with zeros. The readers don't all answer
alike, and that is deliberate. Most files are optional, and a damaged one
counts as absent. A few are a command's whole input, and a damaged one has to
stop it before it writes anything. These tests say which is which.

They go through the functions and commands other code uses, not through the
parsing, so how a file is read can change without touching them.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from streettracker.analysis import dvsa_apply, people, recolor
from streettracker.analysis.alpr.base import resolve_plate_conf_threshold
from streettracker.analysis.alpr.fullframe import load_road_polygon
from streettracker.analysis.alpr.gate import load_plate_support, resolve_plate_gate
from streettracker.analysis.dvsa import DvsaConfig
from streettracker.analysis.parked import load_alpr_entries
from streettracker.analysis.snap_assets import (
    load_bbox_index,
    load_done_bbox_index,
    load_snap_times,
)
from streettracker.analysis.vehicle_locator import VehicleBoxCache, load_alpr_reads
from streettracker.analysis.vehicles import build_vehicles
from streettracker.cli import (
    alpr_colour,
    alpr_label,
    alpr_report,
    alpr_run,
    alpr_score,
    dvsa_label,
)
from streettracker.common.door_zone import DoorZone
from streettracker.common.fileio import atomic_write_json
from streettracker.common.recover import recover_session
from streettracker.common.schema import TrackRecord
from streettracker.common.session_files import SessionFiles
from streettracker.web.aggregate import build_showcase
from streettracker.web.stats import build_stats
from streettracker.web.uk_makes import load_benchmark

#: What a write that never finished can leave behind. ``None``: no file.
_HALF_WRITTEN = {
    "empty": b"",
    "cut-short": b'[{"track_id": 1, "class_na',
    "zero-filled": b"\x00" * 64,
}
_DAMAGE: dict[str, bytes | None] = {"missing": None, **_HALF_WRITTEN}

damaged = pytest.mark.parametrize("left", _DAMAGE.values(), ids=_DAMAGE.keys())
half_written = pytest.mark.parametrize("left", _HALF_WRITTEN.values(), ids=_HALF_WRITTEN.keys())

PLATE = "AB12CDE"
_START = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)


def _leave(path: Path, content: bytes | None) -> None:
    """Put ``path`` in the state the unfinished write left it in."""
    if content is None:
        path.unlink()
    else:
        path.write_bytes(content)


def _track(tid: int, minute: int, class_name: str = "car", **fields: Any) -> dict[str, Any]:
    start = _START + timedelta(minutes=minute)
    end = start + timedelta(seconds=4)
    record = TrackRecord(
        track_id=tid,
        class_id=2 if class_name == "car" else 0,
        class_name=class_name,
        time_start=start.isoformat(),
        time_end=end.isoformat(),
        time_start_unix=start.timestamp(),
        time_end_unix=end.timestamp(),
        time_start_s=60.0 * minute,
        time_end_s=60.0 * minute + 4.0,
        duration_visible=4.0,
        direction="left to right",
        speed_px_s=100.0 + tid,
        color="black",
        lane="middle",
        avg_confidence=0.9,
        displacement_px=400.0,
        net_displacement_px=390.0,
        num_detections=30,
        asset_prefix="vehicle" if class_name == "car" else "person",
    ).to_json_dict()
    return {**record, **fields}


@pytest.fixture(autouse=True)
def _no_per_install_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Away from this machine's own ``configs/`` (calibration, door zone)."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """A finished, enriched session: car 1, whose plate the register knows,
    car 2, known only to the classifiers, and one walker."""
    d = tmp_path / "output" / "session_20261001_120000"
    d.mkdir(parents=True)
    files = SessionFiles(d)
    snap = {
        "main_snaps": [1],
        "main_snap_bboxes": [[10, 20, 110, 80]],
        "main_snap_bboxes_done": [[30, 20, 130, 80]],
        "main_snap_fire_unix": [_START.timestamp() + 1.0],
    }
    records = [_track(1, 0, **snap), _track(2, 5), _track(3, 10, "person")]
    read = {
        "image": "vehicle_1_main_1.jpg",
        "track_id": 1,
        "snap_index": 1,
        "class_name": "vehicle",
        "pipeline": "preferred",
        "det_bbox": [200, 300, 260, 320],
        "ocr_text": PLATE,
        "ocr_conf": 0.99,
        "canonical_uk_shape": True,
    }
    atomic_write_json(files.data, records)
    files.events.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    atomic_write_json(files.meta, {"session_label": d.name, "frame_size": [896, 512]})
    atomic_write_json(files.hourly, {"hours": [], "ir_periods": []})
    atomic_write_json(files.alpr, [read])
    atomic_write_json(files.alpr_by_track, {"tracks": [{"track_id": 1, "best_preferred": read}]})
    label = {
        "make": "FORD",
        "model": "FIESTA",
        "year": 2012,
        "primary_colour": "Red",
        "fuel_type": "Petrol",
        "track_ids": [1],
    }
    atomic_write_json(files.dvsa_labels, {"labels": {PLATE: label}})
    atomic_write_json(
        files.makemodel_by_track, {"tracks": [{"track_id": 2, "make": "BMW", "conf": 0.99}]}
    )
    atomic_write_json(files.bodytype_by_track, {"tracks": [{"track_id": 2, "body_type": "suv"}]})
    atomic_write_json(
        files.colour_by_track,
        {"tracks": [{"track_id": 1, "colour": "grey"}, {"track_id": 2, "colour": "blue"}]},
    )
    atomic_write_json(
        files.people, {"summary": {"n_person_tracks": 1, "walkers": 1, "walks": 1}, "people": []}
    )
    return d


def _contents(*paths: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in paths}


# ----------------------------------------------------------------------
# The lookups the snap commands work from: all optional.


def test_the_undamaged_session_has_something_to_lose(session: Path) -> None:
    assert [r["ocr_text"] for r in load_alpr_entries(session)] == [PLATE]
    assert [r["ocr_text"] for r in load_alpr_reads(session)[(1, 1)]] == [PLATE]
    assert load_bbox_index(session) == ({(1, 1): (10, 20, 110, 80)}, (896, 512))
    assert load_done_bbox_index(session) == {(1, 1): (30, 20, 130, 80)}
    assert load_snap_times(session) == {(1, 1): _START.timestamp() + 1.0}
    assert load_plate_support(session.parent) == Counter({PLATE: 1})


@damaged
def test_plate_reads_are_optional(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).alpr, left)
    assert load_alpr_entries(session) == []
    assert load_alpr_reads(session) == {}


@damaged
def test_snap_lookups_do_without_the_track_records(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).data, left)
    assert load_bbox_index(session) == ({}, (896, 512))
    assert load_done_bbox_index(session) == {}
    assert load_snap_times(session) == {}


@damaged
def test_box_lookup_does_without_the_frame_size(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).meta, left)
    assert load_bbox_index(session) == ({(1, 1): (10, 20, 110, 80)}, None)


@damaged
def test_a_damaged_box_cache_starts_again(session: Path, left: bytes | None) -> None:
    def cache() -> VehicleBoxCache:
        return VehicleBoxCache(session, detector=lambda _image: [(1.0, 2.0, 3.0, 4.0, 0.9)])

    first = cache()
    first.boxes("vehicle_1_main_1.jpg", np.zeros((4, 4, 3), np.uint8))
    first.save()
    assert cache().known() == {"vehicle_1_main_1.jpg": [(1.0, 2.0, 3.0, 4.0)]}

    _leave(SessionFiles(session).vehicle_boxes, left)
    assert cache().known() == {}


@damaged
def test_a_damaged_rollup_supports_no_plate(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).alpr_by_track, left)
    assert load_plate_support(session.parent) == Counter()


# ----------------------------------------------------------------------
# vehicles


def _makes(session: Path) -> dict[str | None, tuple[str | None, str | None]]:
    return {v.plate: (v.make, v.make_model_source) for v in build_vehicles(session)}


def test_vehicles_undamaged(session: Path) -> None:
    assert _makes(session) == {PLATE: ("FORD", "dvsa"), None: ("BMW", "cnn")}


@damaged
def test_vehicles_does_without_the_register(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).dvsa_labels, left)
    assert _makes(session) == {PLATE: (None, None), None: ("BMW", "cnn")}


@damaged
def test_vehicles_does_without_the_classifier(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).makemodel_by_track, left)
    assert _makes(session) == {PLATE: ("FORD", "dvsa"), None: (None, None)}


@damaged
def test_vehicles_does_without_the_single_reads(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).alpr, left)
    assert _makes(session) == {PLATE: ("FORD", "dvsa"), None: ("BMW", "cnn")}


def test_vehicles_without_a_rollup_reads_no_plate(session: Path) -> None:
    _leave(SessionFiles(session).alpr_by_track, None)
    assert [v.plate for v in build_vehicles(session)] == [None, None]


@half_written
@pytest.mark.parametrize("name", ["data", "alpr_by_track"])
def test_vehicles_stops_at_a_half_written_input(session: Path, name: str, left: bytes) -> None:
    _leave(getattr(SessionFiles(session), name), left)
    with pytest.raises(json.JSONDecodeError):
        build_vehicles(session)


def test_vehicles_stops_without_track_records(session: Path) -> None:
    _leave(SessionFiles(session).data, None)
    with pytest.raises(FileNotFoundError):
        build_vehicles(session)


# ----------------------------------------------------------------------
# The showcase and /stats: never stopped by one session's file.


def test_stats_undamaged(session: Path) -> None:
    s = build_stats(session.parent)
    assert s.overall["total_journeys"] == 2
    assert s.makes == [["FORD", 1]]
    assert dict(map(tuple, s.colours)) == {"red": 1, "blue": 1}  # the register over the CNN's grey
    assert dict(map(tuple, s.bodytypes)) == {"hatchback": 1, "suv": 1}
    assert s.people["kinds"]["classified"] == 1
    assert [f["plate"] for f in s.speed["fastest"]] == [None, PLATE]


@damaged
def test_stats_do_without_the_register(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).dvsa_labels, left)
    s = build_stats(session.parent)
    assert s.makes == []
    assert dict(map(tuple, s.colours)) == {"grey": 1, "blue": 1}
    assert dict(map(tuple, s.bodytypes)) == {"suv": 1}


@damaged
def test_stats_do_without_body_types(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).bodytype_by_track, left)
    assert dict(map(tuple, build_stats(session.parent).bodytypes)) == {"hatchback": 1}


@damaged
def test_stats_do_without_colours(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).colour_by_track, left)
    assert dict(map(tuple, build_stats(session.parent).colours)) == {"red": 1, "unknown": 1}


@damaged
def test_stats_do_without_the_people_step(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).people, left)
    s = build_stats(session.parent)
    assert s.people["total"] == 1  # the track itself still counts
    assert s.people["kinds"]["classified"] == s.people["kinds"]["walks"] == 0


@damaged
def test_the_fastest_board_does_without_the_plates(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).alpr_by_track, left)
    assert [f["plate"] for f in build_stats(session.parent).speed["fastest"]] == [None, None]


@half_written
def test_stats_count_no_journeys_from_half_written_records(session: Path, left: bytes) -> None:
    _leave(SessionFiles(session).data, left)
    s = build_stats(session.parent)
    assert (s.overall["n_sessions"], s.overall["total_journeys"]) == (1, 0)
    assert s.makes == [["FORD", 1]]  # its register labels still stand


def test_stats_skip_a_session_without_records(session: Path) -> None:
    _leave(SessionFiles(session).data, None)
    assert build_stats(session.parent).overall["n_sessions"] == 0


def _card(session: Path) -> tuple[str | None, str | None, str | None]:
    (car,) = build_showcase(session.parent)
    assert car.plate == PLATE
    return car.make, car.primary_colour, car.cnn_colour


def test_showcase_undamaged(session: Path) -> None:
    assert _card(session) == ("FORD", "Red", "grey")


@damaged
def test_showcase_does_without_the_register(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).dvsa_labels, left)
    assert _card(session) == (None, None, "grey")


@damaged
def test_showcase_does_without_colours(session: Path, left: bytes | None) -> None:
    _leave(SessionFiles(session).colour_by_track, left)
    assert _card(session) == ("FORD", "Red", None)


# ----------------------------------------------------------------------
# people


def test_people_names_the_records_it_misses(
    session: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = SessionFiles(session)
    _leave(files.data, None)
    assert people.main([str(session)]) == 2
    assert capsys.readouterr().err == f"missing {files.data}\n"


@half_written
def test_people_stops_at_half_written_records(session: Path, left: bytes) -> None:
    files = SessionFiles(session)
    before = _contents(files.people)
    _leave(files.data, left)
    with pytest.raises(json.JSONDecodeError):
        people.main([str(session)])
    assert _contents(files.people) == before


# ----------------------------------------------------------------------
# dvsa-label: the harvest is paid for, so it is only ever replaced when it is
# certainly unusable.


def test_dvsa_label_starts_from_nothing_without_a_harvest(
    session: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = SessionFiles(session).dvsa_labels
    path.unlink()
    with caplog.at_level(logging.WARNING):
        assert dvsa_label._load_existing(path) == {
            "labels": {},
            "unknown": [],
            "skipped_non_canonical": [],
        }
    assert caplog.records == []


@half_written
def test_dvsa_label_says_so_when_it_starts_again(
    session: Path, left: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    path = SessionFiles(session).dvsa_labels
    _leave(path, left)
    with caplog.at_level(logging.WARNING):
        assert dvsa_label._load_existing(path)["labels"] == {}
    (record,) = caplog.records
    assert record.getMessage().startswith(f"[dvsa-label] {path} is corrupt (")
    assert record.getMessage().endswith(") -- starting fresh.")


def test_dvsa_label_stops_at_a_harvest_it_cannot_open(session: Path) -> None:
    path = SessionFiles(session).dvsa_labels
    path.unlink()
    path.mkdir()  # opening a directory fails, as a file another program holds would
    with pytest.raises(OSError):
        dvsa_label._load_existing(path)


def _dvsa_label(session: Path) -> int:
    """Run the command. The plate is in the harvest, so nothing is looked up."""
    config = session.parent / "dvsa.json"
    oauth = {"client_id": "i", "client_secret": "s", "token_url": "http://t.test", "scope": "x"}
    atomic_write_json(config, {"x_api_key": "k", "oauth": oauth})
    return dvsa_label.main([str(session), "--config", str(config)])


@half_written
def test_dvsa_label_stops_at_a_half_written_rollup(session: Path, left: bytes) -> None:
    files = SessionFiles(session)
    before = _contents(files.dvsa_labels)
    _leave(files.alpr_by_track, left)
    with pytest.raises(json.JSONDecodeError):
        _dvsa_label(session)
    assert _contents(files.dvsa_labels) == before


@damaged
@pytest.mark.parametrize("name", ["data", "alpr"])
def test_dvsa_label_does_without_the_parked_car_check(
    session: Path, name: str, left: bytes | None
) -> None:
    files = SessionFiles(session)
    _leave(getattr(files, name), left)
    assert _dvsa_label(session) == 0
    assert json.loads(files.dvsa_labels.read_text())["labels"][PLATE]["track_ids"] == [1]


# ----------------------------------------------------------------------
# dvsa-apply and recolor rewrite the records, so a torn line has to stop them:
# skipping it would drop that track from both files.


@damaged
def test_dvsa_apply_changes_nothing_without_labels(session: Path, left: bytes | None) -> None:
    files = SessionFiles(session)
    assert dvsa_apply.apply_dvsa_labels(session).cars_labelled == 1
    labelled = _contents(files.events, files.data)
    _leave(files.dvsa_labels, left)
    assert dvsa_apply.apply_dvsa_labels(session) == dvsa_apply.ApplyStats()
    assert _contents(files.events, files.data) == labelled


def test_dvsa_apply_command_says_there_are_no_labels(
    session: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _leave(SessionFiles(session).dvsa_labels, None)
    assert dvsa_apply.main([str(session)]) == 2
    assert capsys.readouterr().out == (
        f"[dvsa-apply] no *_dvsa_labels.json in {session} -- run "
        f"`streettracker dvsa-label {session}` first.\n"
    )


@half_written
def test_dvsa_apply_command_reports_nothing_from_half_written_labels(
    session: Path, left: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    _leave(SessionFiles(session).dvsa_labels, left)
    assert dvsa_apply.main([str(session)]) == 0
    assert "0/0 car tracks labelled from 0 DVSA-mapped" in capsys.readouterr().out


def test_dvsa_apply_stops_at_labels_it_cannot_open(session: Path) -> None:
    path = SessionFiles(session).dvsa_labels
    path.unlink()
    path.mkdir()
    with pytest.raises(OSError):
        dvsa_apply.apply_dvsa_labels(session)


def _tear_the_last_event(files: SessionFiles) -> None:
    with files.events.open("a", encoding="utf-8") as fh:
        fh.write('{"track_id": 9, "class_na')


def test_dvsa_apply_stops_at_a_torn_event_line(session: Path) -> None:
    files = SessionFiles(session)
    _tear_the_last_event(files)
    before = _contents(files.events, files.data)
    with pytest.raises(json.JSONDecodeError):
        dvsa_apply.apply_dvsa_labels(session)
    assert _contents(files.events, files.data) == before


def test_dvsa_apply_makes_no_data_file_of_its_own(session: Path) -> None:
    files = SessionFiles(session)
    _leave(files.data, None)
    assert dvsa_apply.apply_dvsa_labels(session).cars_labelled == 1
    assert not files.data.exists()


def test_recolor_stops_at_a_torn_event_line(session: Path) -> None:
    files = SessionFiles(session)
    _tear_the_last_event(files)
    before = _contents(files.events, files.data, files.hourly)
    with pytest.raises(json.JSONDecodeError):
        recolor.recolor_session(session)
    assert _contents(files.events, files.data, files.hourly) == before


@half_written
def test_recolor_stops_at_a_half_written_rollup(session: Path, left: bytes) -> None:
    files = SessionFiles(session)
    _leave(files.hourly, left)
    with pytest.raises(json.JSONDecodeError):
        recolor.recolor_session(session)
    assert files.hourly.read_bytes() == left


def test_recolor_writes_only_the_files_that_exist(session: Path) -> None:
    files = SessionFiles(session)
    _leave(files.data, None)
    _leave(files.hourly, None)
    assert recolor.recolor_session(session).records_total == 3
    assert not (files.data.exists() or files.hourly.exists() or files.summary_html.exists())


# ----------------------------------------------------------------------
# alpr-colour, alpr-label, alpr-report, alpr-score: the plate reads are the
# whole input.

_PLATE_TOOLS = [alpr_label, alpr_report, alpr_score]
plate_tools = pytest.mark.parametrize(
    "tool", _PLATE_TOOLS, ids=[m.__name__.rsplit(".", 1)[1] for m in _PLATE_TOOLS]
)


@plate_tools
def test_plate_tools_say_there_are_no_reads(
    session: Path, tool: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    _leave(SessionFiles(session).alpr, None)
    assert tool.main([str(session)]) == 1
    assert capsys.readouterr().err.startswith(f"no *_alpr.json in {session}; run `streettracker")


@half_written
@plate_tools
@pytest.mark.parametrize("name", ["alpr", "alpr_labels"])
def test_plate_tools_stop_at_a_half_written_file(
    session: Path, tool: ModuleType, name: str, left: bytes
) -> None:
    path = getattr(SessionFiles(session), name)
    path.touch()
    _leave(path, left)
    names = {p.name for p in session.iterdir()}
    with pytest.raises(json.JSONDecodeError):
        tool.main([str(session)])
    assert {p.name for p in session.iterdir()} == names


def test_alpr_colour_says_which_file_it_misses(
    session: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = SessionFiles(session)
    _leave(files.alpr, None)
    assert alpr_colour.main([str(session)]) == 2
    assert capsys.readouterr().err == (f"[alpr-colour] missing {files.alpr}; run alpr-run first\n")


@half_written
def test_alpr_colour_stops_at_half_written_reads(session: Path, left: bytes) -> None:
    files = SessionFiles(session)
    before = _contents(files.alpr_by_track)
    _leave(files.alpr, left)
    with pytest.raises(json.JSONDecodeError):
        alpr_colour.main([str(session)])
    assert _contents(files.alpr_by_track) == before
    assert not files.static_plates.exists()


# ----------------------------------------------------------------------
# A session folder that was copied under another name. Its files keep the old
# label. The commands written for that case still find them.

_LABEL = "session_20261001_120000"


@pytest.fixture
def renamed(session: Path) -> Path:
    return session.rename(session.with_name("copied"))


def test_dvsa_apply_in_a_renamed_folder(renamed: Path) -> None:
    names = {p.name for p in renamed.iterdir()}
    assert dvsa_apply.apply_dvsa_labels(renamed).cars_labelled == 1
    first = json.loads((renamed / f"{_LABEL}_data.json").read_text())[0]
    assert (first["make"], first["make_model_source"]) == ("FORD", "dvsa")
    assert {p.name for p in renamed.iterdir()} == names


def test_recolor_in_a_renamed_folder(renamed: Path) -> None:
    names = {p.name for p in renamed.iterdir()}
    assert recolor.recolor_session(renamed).records_total == 3
    assert json.loads((renamed / f"{_LABEL}_hourly.json").read_text()) != {
        "hours": [],
        "ir_periods": [],
    }
    assert {p.name for p in renamed.iterdir()} == names


def test_plate_tools_in_a_renamed_folder(renamed: Path) -> None:
    """All three find the reads. Only the report also finds the old hand
    labels; label and score look for them under the folder's own name."""
    old_labels = {"vehicle_1_main_1.jpg": {"plate": "ZZ99ZZZ"}}
    atomic_write_json(renamed / f"{_LABEL}_alpr_labels.json", old_labels)
    assert [tool.main([str(renamed)]) for tool in _PLATE_TOOLS] == [0, 0, 0]
    scores = json.loads((renamed / "copied_alpr_scores.json").read_text())
    assert (scores["n_records"], scores["n_labels"]) == (1, 0)
    assert "ZZ99ZZZ" in (renamed / "copied_alpr_report.html").read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# recover-session exists for torn logs: it keeps every whole line.


def test_recovery_keeps_the_whole_lines_of_both_logs(session: Path) -> None:
    files = SessionFiles(session)
    _leave(files.data, None)
    _leave(files.meta, None)
    _tear_the_last_event(files)
    dark = _START.timestamp()
    files.ir_events.write_text(
        f'{{"event": "start", "unix": {dark}}}\n\n'
        f'{{"event": "end", "unix": {dark + 60.0}}}\n'
        '{"event": "st',
        encoding="utf-8",
    )
    assert recover_session(session).n_records == 3
    assert [r["track_id"] for r in json.loads(files.data.read_text())] == [1, 2, 3]
    (period,) = json.loads(files.meta.read_text())["ir_periods"]
    assert period["duration_s"] == 60.0


# ----------------------------------------------------------------------
# Settings and reference data read the same way.


@damaged
def test_a_damaged_door_zone_is_no_door_zone(tmp_path: Path, left: bytes | None) -> None:
    path = tmp_path / "door_zone.json"
    path.write_text('{"polygon_frac": [[0.7, 0.0], [1.0, 0.0], [1.0, 1.0], [0.7, 1.0]]}')
    zone = DoorZone.load(path)
    assert zone is not None and zone.contains([0.8, 0.5])
    _leave(path, left)
    assert DoorZone.load(path) is None


@damaged
def test_a_damaged_make_benchmark_is_no_benchmark(tmp_path: Path, left: bytes | None) -> None:
    path = tmp_path / "uk_car_makes.json"
    path.touch()
    _leave(path, left)
    assert load_benchmark(path) is None


def _what_is_wrong_with(content: bytes) -> str:
    try:
        json.loads(content)
    except json.JSONDecodeError as exc:
        return str(exc)
    raise AssertionError("that is good JSON")


@half_written
@pytest.mark.parametrize("resolve", [resolve_plate_gate, resolve_plate_conf_threshold])
def test_a_half_written_plate_gate_is_an_error(
    _isolated_plate_conf_config: Path, resolve: Callable[[], Any], left: bytes
) -> None:
    """Falling back to the default gate would quietly undo a calibration."""
    path = _isolated_plate_conf_config
    assert resolve()[1] == "default"  # no file at all is fine
    path.parent.mkdir()
    path.write_bytes(left)
    with pytest.raises(ValueError) as exc:
        resolve()
    assert str(exc.value) == f"{path}: unreadable ({_what_is_wrong_with(left)})"


@half_written
@pytest.mark.parametrize(
    ("option", "load", "nothing"),
    [
        ("--road-polygon", load_road_polygon, None),
        ("--ghost-mask", alpr_run._load_ghost_mask, ([], None)),
    ],
)
def test_alpr_run_says_which_scene_file_it_ignores(
    tmp_path: Path,
    option: str,
    load: Callable[[Path], Any],
    nothing: Any,
    left: bytes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "scene.json"
    assert load(path) == nothing
    assert capsys.readouterr().err.startswith(f"[alpr] {option} {path}: not found")
    path.write_bytes(left)
    assert load(path) == nothing
    assert capsys.readouterr().err == (
        f"[alpr] {option} {path}: parse error ({_what_is_wrong_with(left)}), ignoring\n"
    )


@damaged
def test_dvsa_credentials_are_never_guessed(tmp_path: Path, left: bytes | None) -> None:
    path = tmp_path / "dvsa.json"
    path.touch()
    _leave(path, left)
    with pytest.raises(FileNotFoundError if left is None else json.JSONDecodeError):
        DvsaConfig.from_json_file(path)
