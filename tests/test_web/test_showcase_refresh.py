"""A refresh of the gallery reuses what it worked out before, and must give
exactly what a rebuild from nothing gives.

``build_showcase`` keeps two things per session: what it read from the
session's folder, and the session's cars grouped by plate. The first holds
until one of the session's files, its pictures or the plate gate changes. The
second also depends on which of the session's plates other sessions have read.
Nearly every test here changes one of those, builds the gallery, and builds it
again with nothing kept: the two must be equal.
"""

from __future__ import annotations

import dataclasses
import json
import os
import random
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from streettracker.analysis.alpr import gate as gate_mod
from streettracker.common.fileio import atomic_write_json, require_json
from streettracker.common.filememo import FileMemo
from streettracker.common.schema import TrackRecord
from streettracker.common.session_files import SessionFiles
from streettracker.web import aggregate
from streettracker.web.aggregate import build_showcase

A = "session_20260601_080000"
B = "session_20260602_080000"
C = "session_20260603_080000"

# ----------------------------------------------------------------------
# An output root that changes the way a real one does.


class _Output:
    """Sessions under ``root``. Every change is dated later than the one
    before it, and all of them long ago: a folder's date only counts once the
    folder has been still for a minute."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._clock = 1_700_000_000

    def files(self, session: str) -> SessionFiles:
        return SessionFiles(self.root / session)

    def _date(self, *paths: Path) -> None:
        self._clock += 10
        for path in paths:
            os.utime(path, (self._clock, self._clock))

    def write(self, path: Path, payload: Any, *, in_place: bool = False) -> None:
        """Replace the file, as the commands do. Writing in place shows on the
        file alone: the folder keeps its date."""
        if in_place and path.exists():
            path.write_text(json.dumps(payload), encoding="utf-8")
            self._date(path)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, payload)
        self._date(path, path.parent)

    def remove(self, path: Path) -> None:
        path.unlink()
        self._date(path.parent)

    def picture(self, session: str, name: str) -> None:
        (self.root / session / name).write_bytes(b"\xff\xd8\xff\xd9")
        self._date(self.root / session)


def _car(tid: int, session: str, minute: int = 0, **changes: Any) -> dict[str, Any]:
    """One car's track record, on the session's date."""
    date = f"{session[8:12]}-{session[12:14]}-{session[14:16]}"
    unix = 1_780_000_000.0 + int(session[14:16]) * 86_400 + minute * 60
    record = TrackRecord(
        track_id=tid,
        class_id=2,
        class_name="car",
        time_start=f"{date}T{8 + minute // 60:02d}:{minute % 60:02d}:00+01:00",
        time_end=f"{date}T{8 + minute // 60:02d}:{minute % 60:02d}:06+01:00",
        time_start_unix=unix,
        time_end_unix=unix + 6.0,
        time_start_s=0.0,
        time_end_s=6.0,
        duration_visible=6.0,
        direction="left to right",
        speed_px_s=100.0,
        color="white",
        lane="middle",
        avg_confidence=0.9,
        displacement_px=500.0,
        net_displacement_px=480.0,
        num_detections=30,
        asset_prefix="vehicle",
        main_snaps=[1],
    )
    return {**dataclasses.asdict(record), **changes}


def _best(tid: int, plate: str, conf: float = 0.97, n_agree: int = 0) -> dict[str, Any]:
    """A track's row in the plate rollup."""
    read = {
        "track_id": tid,
        "snap_index": 1,
        "image": f"vehicle_{tid}_main_1.jpg",
        "ocr_text": plate,
        "ocr_conf": conf,
        "n_agree": n_agree,
    }
    return {"track_id": tid, "best_preferred": read}


def _read(tid: int, plate: str, conf: float = 0.97, snap: int = 1, x: float = 2000.0) -> dict:
    """One picture's plate read, at ``x`` in the picture."""
    return {
        "image": f"vehicle_{tid}_main_{snap}.jpg",
        "track_id": tid,
        "snap_index": snap,
        "pipeline": "preferred",
        "det_bbox": [x, 440.0, x + 130.0, 474.0],
        "ocr_text": plate,
        "ocr_conf": conf,
    }


def _register(plate: str, make: str, colour: str = "White") -> dict[str, Any]:
    return {plate: {"make": make, "model": "X", "year": 2018, "primary_colour": colour}}


def _two_sessions(root: Path) -> _Output:
    """Session A, where every file a session can bring to the gallery matters,
    and session B, where one of its cars comes back a day later.

    In A, cars 11 to 15 pass a parked car whose plate is read off all of them
    at one spot, so it is the parked car's, and none of theirs."""
    out = _Output(root)
    files = out.files(A)
    passing = range(11, 16)
    out.write(
        files.data,
        [_car(1, A, 0), _car(2, A, 5), *(_car(t, A, t * 4) for t in passing), _car(90, A, 100)],
    )
    out.write(
        files.alpr_by_track,
        {
            "tracks": [
                _best(1, "AB12CDE"),
                _best(2, "CD34EFG"),
                *(_best(t, "EF56GHJ") for t in passing),
                _best(90, "EF56GHJ"),
            ]
        },
    )
    out.write(
        files.alpr,
        [*(_read(t, "EF56GHJ") for t in passing), _read(90, "EF56GHJ", x=900.0)],
    )
    out.write(files.dvsa_labels, {"labels": _register("AB12CDE", "FORD", "Blue")})
    out.write(files.makemodel_by_track, {"tracks": [{"track_id": 2, "make": "KIA", "conf": 0.9}]})
    out.write(files.colour_by_track, {"tracks": [{"track_id": 1, "colour": "blue"}]})
    for name in ("vehicle_1.jpg", "vehicle_1_hq.jpg", "vehicle_1_main_1.jpg"):
        out.picture(A, name)
    out.write(out.files(B).data, [_car(1, B)])
    out.write(out.files(B).alpr_by_track, {"tracks": [_best(1, "AB12CDE")]})
    return out


# ----------------------------------------------------------------------
# Building it with what was kept, and from nothing.


@pytest.fixture(autouse=True)
def _nothing_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    _forget(monkeypatch)


def _forget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aggregate, "_READ", FileMemo())
    monkeypatch.setattr(aggregate, "_GROUPED", FileMemo())
    monkeypatch.setattr(gate_mod, "_FILE_SUPPORT", FileMemo())
    monkeypatch.setattr(gate_mod, "_SUPPORT_CACHE", {})


@pytest.fixture
def work(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The sessions that ``refresh`` read or grouped, in order."""
    done: list[tuple[str, str]] = []

    def noted(what: str, real: Callable[..., Any]) -> Callable[..., Any]:
        def call(session_dir: Path, *args: Any) -> Any:
            done.append((what, session_dir.name))
            return real(session_dir, *args)

        return call

    monkeypatch.setattr(aggregate, "_read_session", noted("read", aggregate._read_session))
    monkeypatch.setattr(aggregate, "_group_session", noted("group", aggregate._group_session))
    return done


def refresh(out: _Output, work: list[tuple[str, str]] | None = None, **kwargs: Any) -> Any:
    """The gallery as the site gets it, by plate, checked against a rebuild
    with nothing kept. That rebuild leaves no trace in ``work``."""
    kept = [car.to_json_dict() for car in build_showcase(out.root, **kwargs)]
    n = len(work) if work is not None else 0
    with pytest.MonkeyPatch.context() as mp:
        _forget(mp)
        fresh = [car.to_json_dict() for car in build_showcase(out.root, **kwargs)]
    if work is not None:
        del work[n:]
    assert kept == fresh
    return {car["plate"]: car for car in kept}


# ----------------------------------------------------------------------
# What a change leads to.


def test_a_session_is_worked_out_once(tmp_path: Path, work: list[tuple[str, str]]) -> None:
    out = _two_sessions(tmp_path / "output")
    first = refresh(out, work)
    assert work == [("read", A), ("group", A), ("read", B), ("group", B)]
    # Every file counts for something: see _two_sessions.
    assert list(first) == ["AB12CDE", "CD34EFG", "EF56GHJ"]
    assert first["AB12CDE"]["n_dates"] == 2 and first["AB12CDE"]["make"] == "FORD"
    assert first["AB12CDE"]["cnn_colour"] == "blue"
    assert first["AB12CDE"]["thumb"] == f"/images/{A}/vehicle_1.jpg"
    assert first["CD34EFG"]["make"] == "KIA"
    assert first["EF56GHJ"]["n_visits"] == 1 and first["EF56GHJ"]["parked_episodes"]

    work.clear()
    assert refresh(out, work) == first
    assert work == []


@pytest.mark.parametrize(
    ("name", "content", "what_changes"),
    [
        ("data", [_car(1, A)], lambda cars: "CD34EFG" not in cars),
        (
            "alpr_by_track",
            {"tracks": [_best(1, "XY21ZAB")]},
            lambda cars: "XY21ZAB" in cars and cars["AB12CDE"]["n_dates"] == 1,
        ),
        ("alpr", [], lambda cars: cars["EF56GHJ"]["n_visits"] == 6),
        (
            "dvsa_labels",
            {"labels": _register("AB12CDE", "SEAT")},
            lambda cars: cars["AB12CDE"]["make"] == "SEAT",
        ),
        (
            "makemodel_by_track",
            {"tracks": [{"track_id": 2, "make": "SKODA", "conf": 0.9}]},
            lambda cars: cars["CD34EFG"]["make"] == "SKODA",
        ),
        (
            "colour_by_track",
            {"tracks": [{"track_id": 1, "colour": "black"}]},
            lambda cars: cars["AB12CDE"]["cnn_colour"] == "black",
        ),
    ],
)
def test_each_file_of_a_session_is_watched(
    tmp_path: Path,
    work: list[tuple[str, str]],
    name: str,
    content: Any,
    what_changes: Callable[[Any], bool],
) -> None:
    out = _two_sessions(tmp_path / "output")
    before = refresh(out)
    assert not what_changes(before)

    path = getattr(out.files(A), name)
    was = require_json(path)
    work.clear()
    out.write(path, content, in_place=True)
    assert what_changes(refresh(out, work))
    assert work == [("read", A), ("group", A)]  # that session, and no other

    out.write(path, was)
    assert refresh(out, work) == before
    if name != "data":  # without that one it isn't a session
        out.remove(path)
        assert refresh(out, work) != before


def test_nothing_else_is_read_from_a_session(tmp_path: Path) -> None:
    """The watched files are the files it opens. One that a later change
    starts to read, and nobody adds to the list, would go stale unseen."""
    out = _two_sessions(tmp_path / "output")
    session = out.root / A
    opened: set[Path] = set()
    listening = True

    def note(event: str, args: tuple[Any, ...]) -> None:
        if listening and event in ("open", "os.scandir", "os.listdir"):
            opened.add(Path(str(args[0])))

    sys.addaudithook(note)  # for good: Python has no way to take one out
    aggregate._read_session(session, gate_mod.plate_gate())
    listening = False
    # The folder itself is listed for the pictures: hence its own stamp.
    assert {path for path in opened if session in (path, *path.parents)} == {
        session,
        *aggregate._session_files(session),
    }


def test_pictures_can_come_and_go(tmp_path: Path, work: list[tuple[str, str]]) -> None:
    """``pull --crops-only`` adds pictures to a session and changes no JSON."""
    out = _two_sessions(tmp_path / "output")
    assert refresh(out)["CD34EFG"]["thumb"] is None
    work.clear()

    out.picture(A, "vehicle_2_hq.jpg")
    assert refresh(out, work)["CD34EFG"]["thumb"] == f"/images/{A}/vehicle_2_hq.jpg"
    assert work == [("read", A), ("group", A)]

    out.remove(out.root / A / "vehicle_1.jpg")
    assert refresh(out, work)["AB12CDE"]["thumb"] == f"/images/{A}/vehicle_1_hq.jpg"
    assert work[2:] == [("read", A), ("group", A)]


def test_a_folder_still_filling_up_is_read_every_time(
    tmp_path: Path, work: list[tuple[str, str]]
) -> None:
    """Two pictures can arrive in one tick of the disk's clock, and leave the
    folder with the date it had after the first."""
    out = _two_sessions(tmp_path / "output")
    folder = out.root / A
    folder.touch()
    now = folder.stat()
    assert refresh(out)["CD34EFG"]["thumb"] is None
    (folder / "vehicle_2.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    os.utime(folder, ns=(now.st_atime_ns, now.st_mtime_ns))
    work.clear()
    assert refresh(out, work)["CD34EFG"]["thumb"] == f"/images/{A}/vehicle_2.jpg"
    assert work == [("read", A), ("group", A)]


def test_a_change_of_the_plate_gate_reads_every_session_again(
    tmp_path: Path, work: list[tuple[str, str]], _isolated_plate_conf_config: Path
) -> None:
    out = _two_sessions(tmp_path / "output")
    out.write(out.files(B).alpr_by_track, {"tracks": [_best(1, "AB12CDE", 0.92)]})
    before = refresh(out)
    assert before["AB12CDE"]["n_visits"] == 2
    work.clear()

    out.write(_isolated_plate_conf_config, {"plate_conf_threshold": 0.95})
    assert refresh(out, work)["AB12CDE"]["n_visits"] == 1
    assert [w for w in work if w[0] == "read"] == [("read", A), ("read", B)]

    # The combined gate wants a second track for CD34EFG, which has none.
    out.write(_isolated_plate_conf_config, {"plate_gate": "combined"})
    assert set(refresh(out)) == {"AB12CDE", "EF56GHJ"}
    out.remove(_isolated_plate_conf_config)
    assert refresh(out) == before


def test_another_sessions_reads_can_make_a_read_count(
    tmp_path: Path, work: list[tuple[str, str]], _isolated_plate_conf_config: Path
) -> None:
    """Under the combined gate, a plate read on one track counts once another
    track anywhere has read it too."""
    out = _Output(tmp_path / "output")
    out.write(_isolated_plate_conf_config, {"plate_gate": "combined"})
    out.write(out.files(A).data, [_car(1, A), _car(2, A, 5)])
    out.write(
        out.files(A).alpr_by_track,
        {"tracks": [_best(1, "AB12CDE", 0.85), _best(2, "CD34EFG", 0.85, n_agree=1)]},
    )
    assert set(refresh(out)) == {"CD34EFG"}
    work.clear()

    # A second session reads it. A's files are the same, so they stay closed.
    out.write(out.files(B).data, [_car(7, B)])
    out.write(out.files(B).alpr_by_track, {"tracks": [_best(7, "AB12CDE", 0.85)]})
    assert refresh(out, work)["AB12CDE"]["n_sessions"] == 2
    assert work == [("group", A), ("read", B), ("group", B)]
    work.clear()

    # A third brings support for plates that A and B don't wait for.
    out.write(out.files(C).data, [_car(1, C), _car(2, C, 5), _car(3, C, 9)])
    out.write(
        out.files(C).alpr_by_track,
        {"tracks": [_best(t, p) for t, p in ((1, "ZZ99ZZZ"), (2, "ZZ99ZZZ"), (3, "CD34EFG"))]},
    )
    assert set(refresh(out, work)) == {"AB12CDE", "CD34EFG", "ZZ99ZZZ"}
    assert work == [("read", C), ("group", C)]
    work.clear()

    # The second session changes its mind, and the read stops counting in A.
    out.write(out.files(B).alpr_by_track, {"tracks": [_best(7, "AB12CDX", 0.85)]})
    assert "AB12CDE" not in refresh(out, work)
    assert work == [("group", A), ("read", B), ("group", B)]


def test_a_parked_cars_plate_and_the_read_behind_it_both_need_support(
    tmp_path: Path, _isolated_plate_conf_config: Path
) -> None:
    """Car 15's best read is the parked car's plate, so its own second-best
    read names it. Both have to pass the gate, each with its own support."""
    out = _two_sessions(tmp_path / "output")
    out.write(_isolated_plate_conf_config, {"plate_gate": "combined"})
    files = out.files(A)
    reads = require_json(files.alpr)
    out.write(files.alpr, [*reads, _read(15, "GH78JKL", 0.85, snap=2, x=900.0)])
    out.write(files.alpr_by_track, {"tracks": [_best(15, "EF56GHJ")]})

    def named_once_others_read(*plates: str) -> bool:
        rows = [_best(tid, plate, 0.5) for tid, plate in enumerate(plates)]
        out.write(out.files(B).alpr_by_track, {"tracks": rows})
        return "GH78JKL" in refresh(out)

    assert not named_once_others_read("EF56GHJ")
    assert not named_once_others_read("GH78JKL", "GH78JKL")
    assert not named_once_others_read("EF56GHJ", "GH78JKL")
    assert named_once_others_read("EF56GHJ", "GH78JKL", "GH78JKL")


def test_sessions_can_come_and_go(tmp_path: Path, work: list[tuple[str, str]]) -> None:
    out = _two_sessions(tmp_path / "output")
    before = refresh(out)
    work.clear()

    out.write(out.files(C).data, [_car(1, C)])
    out.write(out.files(C).alpr_by_track, {"tracks": [_best(1, "CD34EFG")]})
    assert refresh(out, work)["CD34EFG"]["n_sessions"] == 2
    assert work == [("read", C), ("group", C)]
    work.clear()

    shutil.rmtree(out.root / C)
    assert refresh(out, work) == before
    assert work == []

    # Back again under the same name, with other cars in it.
    out.write(out.files(C).data, [_car(1, C)])
    out.write(out.files(C).alpr_by_track, {"tracks": [_best(1, "ZZ99ZZZ")]})
    assert "ZZ99ZZZ" in refresh(out, work)


def test_merging_two_cards_needs_no_session(tmp_path: Path, work: list[tuple[str, str]]) -> None:
    out = _two_sessions(tmp_path / "output")
    before = refresh(out)
    work.clear()
    merged = refresh(out, work, merge_map={"CD34EFG": "AB12CDE"})
    assert merged["AB12CDE"]["n_visits"] == 3 and "CD34EFG" not in merged
    assert refresh(out, work) == before
    assert work == []


def test_a_result_can_be_changed_without_touching_what_is_kept(tmp_path: Path) -> None:
    out = _two_sessions(tmp_path / "output")
    before = refresh(out)
    for car in build_showcase(out.root):
        with pytest.raises(dataclasses.FrozenInstanceError):
            car.images[0].thumb = "other.jpg"  # type: ignore[misc]
        for episode in car.parked_episodes:
            episode["track_ids"].append(999)
            episode["plate"] = "other"
        car.images.clear()
        car.parked_episodes.clear()
        car.directions["sideways"] = 9
        car.colors.clear()
        car.plate_variants.append("other")
        car.classification_evidence.clear()
    assert refresh(out) == before


# ----------------------------------------------------------------------
# Any change at all, in any order.

# Close enough to fold together, at one character apart, in the first pairs.
_PLATES = ("AB12CDE", "AB12CDF", "CD34EFG", "CD34EFH", "EF56GHJ", "EF56GHK", "GH78JKL", "M123ABC")


class _Changes:
    """Random things that happen to an output root."""

    def __init__(self, out: _Output, gate_config: Path, rng: random.Random) -> None:
        self.out, self.gate_config, self.rng = out, gate_config, rng
        self.merge_map: dict[str, str] = {}

    def _write(self, path: Path, payload: Any) -> None:
        self.out.write(path, payload, in_place=self.rng.random() < 0.5)

    def _sessions(self) -> list[str]:
        return sorted(d.name for d in self.out.root.iterdir())

    def _any_files(self) -> SessionFiles:
        return self.out.files(self.rng.choice(self._sessions()))

    def _tids(self) -> list[int]:
        # Some come twice: an ID the tracker finds again gets a second record.
        return [self.rng.randrange(1, 16) for _ in range(self.rng.randrange(4, 14))]

    def new_session(self) -> None:
        files = self.out.files(f"session_202606{self.rng.randrange(1, 9):02d}_080000")
        self.write_data(files)
        self.write_reads(files)
        self.write_pictures_reads(files)

    def write_data(self, files: SessionFiles | None = None) -> None:
        files, rng = files or self._any_files(), self.rng
        records = [
            _car(
                tid,
                files.label,
                rng.randrange(0, 40),  # some start in the same minute
                class_name=rng.choice(("car", "car", "car", "person")),
                direction=rng.choice(("left to right", "right to left", "unknown")),
                color=rng.choice(("white", "blue", "red", "unknown", None)),
                speed_px_s=rng.choice((3.0, 80.0, 120.0)),
            )
            for tid in self._tids()
        ]
        self._write(files.data, records)

    def write_reads(self, files: SessionFiles | None = None) -> None:
        files, rng = files or self._any_files(), self.rng
        rows = []
        for tid in sorted(set(self._tids())):
            plate = rng.choice((*_PLATES, "NOTAPLATE"))
            row = _best(tid, plate, rng.choice((0.7, 0.82, 0.93, 1.0)), rng.choice((0, 0, 1)))
            if rng.random() < 0.3:
                row["consensus_preferred"] = {
                    "ocr_text": rng.choice((plate, "AB12CDE")),
                    "ocr_conf": 0.99,
                    "best_image": f"vehicle_{tid}_main_2.jpg",
                    "best_snap_index": 2,
                }
            rows.append(row)
        self._write(files.alpr_by_track, {"tracks": rows})

    def write_pictures_reads(self, files: SessionFiles | None = None) -> None:
        files, rng = files or self._any_files(), self.rng
        parked = rng.choice(_PLATES)
        reads = [_read(tid, parked, 0.95) for tid in rng.sample(range(1, 16), 8)]
        reads += [
            _read(tid, rng.choice(_PLATES), 0.9, snap=2, x=rng.choice((300.0, 1200.0)))
            for tid in self._tids()
        ]
        self._write(files.alpr, reads)

    def write_register(self) -> None:
        rng = self.rng
        rows: dict[str, Any] = {}
        for plate in rng.sample(_PLATES, 5):
            make = rng.choice(("FORD", "SEAT", "KIA"))
            rows |= _register(plate, make, rng.choice(("Red", "White", "Blue")))
        self._write(self._any_files().dvsa_labels, {"labels": rows})

    def write_predictions(self) -> None:
        files, rng = self._any_files(), self.rng
        what, path = rng.choice((("make", "makemodel_by_track"), ("colour", "colour_by_track")))
        rows = [
            {"track_id": tid, what: rng.choice(("RED", "KIA", None)), "conf": rng.random()}
            for tid in sorted(set(self._tids()))
        ]
        self._write(getattr(files, path), {"tracks": rows})

    def lose_a_file(self) -> None:
        files = self._any_files()
        names = ("alpr", "alpr_by_track", "dvsa_labels", "makemodel_by_track", "colour_by_track")
        there = [p for p in (getattr(files, n) for n in names) if p.exists()]
        if there:
            self.out.remove(self.rng.choice(there))

    def lose_a_session(self) -> None:
        if len(self._sessions()) > 2:
            shutil.rmtree(self._any_files().session_dir)

    def add_a_picture(self) -> None:
        tid, kind = self.rng.randrange(1, 16), self.rng.choice(("", "_hq", "_main_1", "_main_2"))
        self.out.picture(self._any_files().label, f"vehicle_{tid}{kind}.jpg")

    def change_the_gate(self) -> None:
        settings = [
            {"plate_gate": "combined"},
            {"plate_gate": "combined", "min_support": 3},
            {"plate_conf_threshold": self.rng.choice((0.75, 0.9, 0.95))},
        ]
        self._write(self.gate_config, self.rng.choice(settings))

    def merge_cards(self) -> None:
        self.merge_map = dict([self.rng.sample(_PLATES, 2)]) if self.rng.random() < 0.7 else {}

    def one(self) -> None:
        """Mostly changes to one session's files, sometimes anything else."""
        self.rng.choice(
            [
                self.write_data,
                self.write_reads,
                self.write_reads,
                self.write_pictures_reads,
                self.write_register,
                self.write_predictions,
                self.lose_a_file,
                self.add_a_picture,
                self.new_session,
                self.lose_a_session,
                self.change_the_gate,
                self.merge_cards,
            ]
        )()


@pytest.mark.parametrize("seed", range(6))
def test_after_any_changes_it_equals_a_rebuild(
    tmp_path: Path, _isolated_plate_conf_config: Path, seed: int
) -> None:
    out = _Output(tmp_path / "output")
    changes = _Changes(out, _isolated_plate_conf_config, random.Random(seed))
    changes.out.write(_isolated_plate_conf_config, {"plate_gate": "combined"})
    for _ in range(4):
        changes.new_session()
    sizes = set()
    for _ in range(25):
        for _ in range(changes.rng.choice((1, 1, 1, 3))):
            changes.one()
        sizes.add(len(refresh(out, merge_map=changes.merge_map)))
    assert len(sizes) > 1  # the changes did change something
