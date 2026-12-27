"""The record types: the same fields as the dataclasses they mirror, and the
type checkers refusing a field that a record hasn't got, or can lack.

That the files the commands write fit the types is checked beside each
command's own tests, with ``tests/record_shapes.py``."""

from __future__ import annotations

import dataclasses
import re
import subprocess
import sys
import typing
from pathlib import Path
from typing import Any

import pytest

from streettracker.analysis.people import PersonTrack
from streettracker.common import records
from streettracker.common.schema import DeviceClocks, IRPeriod, SessionMeta, TrackRecord

from ..record_shapes import file_mismatches, mismatches

_REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("row", "dataclass", "added"),
    [
        (records.TrackRow, TrackRecord, set()),
        (records.MetaRow, SessionMeta, {"recovered", "clock_corrected"}),
        (records.IRPeriodRow, IRPeriod, set()),
        (records.DeviceClocksRow, DeviceClocks, set()),
        (records.PersonRow, PersonTrack, set()),
    ],
)
def test_a_row_has_the_fields_of_its_dataclass(row: Any, dataclass: Any, added: set[str]) -> None:
    fields, hints = typing.get_type_hints(dataclass), typing.get_type_hints(row)
    assert hints.keys() - fields.keys() == added
    assert fields.keys() <= hints.keys()
    # Nested dataclasses are rows of their own in the file.
    nested = {"ir_periods", "device_clocks"}
    assert {n: hints[n] for n in fields if n not in nested} == {
        n: t for n, t in fields.items() if n not in nested
    }


def test_a_field_a_track_can_lack_has_a_default() -> None:
    """A session recorded before the field came can only be read back into a
    ``TrackRecord`` when the field has one."""
    optional = records.TrackRow.__optional_keys__
    for f in dataclasses.fields(TrackRecord):
        no_default = f.default is f.default_factory is dataclasses.MISSING
        assert not (f.name in optional and no_default), f.name


# ----------------------------------------------------------------------
# The checker the other tests use.

_SNAP: dict[str, Any] = {
    "track_id": 1,
    "snap_index": 1,
    "image": "vehicle_1_main_1.jpg",
    "has_bbox": True,
    "crop_source": None,
    "box": [1, 2, 3, 4],
    "colour": "red",
    "conf": 0.9,
}


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({}, []),
        ({"conf": 1}, []),  # JSON writes 1.0 as it likes
        ({"conf": None}, []),
        ({"conf": "0.9"}, ["x.conf: str, not float"]),
        ({"conf": True}, ["x.conf: bool, not float"]),
        ({"track_id": True}, ["x.track_id: bool, not int"]),
        ({"has_bbox": 1}, ["x.has_bbox: int, not bool"]),
        ({"box": [1, 2.5]}, ["x.box[]: float, not int"]),
        ({"box": "1,2"}, ["x.box: str, not a list"]),
        ({"colr": "red"}, ["x.colr: no such field in ColourSnapRow"]),
    ],
)
def test_the_checker_says_what_does_not_fit(change: dict[str, Any], said: list[str]) -> None:
    assert list(mismatches({**_SNAP, **change}, records.ColourSnapRow, "x")) == said


def test_the_checker_misses_a_field_only_if_it_is_required() -> None:
    without = {k: v for k, v in _SNAP.items() if k not in ("box", "colour")}
    assert list(mismatches(without, records.ColourSnapRow, "x")) == ["x.colour: missing"]


def test_the_checker_looks_inside_dictionaries_and_lists() -> None:
    labels = {"labels": {"AB12CDE": {}}, "unknown": [3], "skipped_non_canonical": []}
    found = set(mismatches(labels, records.DvsaLabels, "x"))
    assert "x.labels{}.make: missing" in found
    assert "x.unknown[]: int, not str" in found


def test_the_checker_wants_the_files_it_is_asked_about(tmp_path: Path) -> None:
    assert file_mismatches(tmp_path) == set()
    with pytest.raises(FileNotFoundError):
        file_mismatches(tmp_path, "alpr")


# ----------------------------------------------------------------------
# What mypy says, with the plugin that pyproject.toml switches on.

_CODE = """
from pathlib import Path
from typing import Any, Final, TypeVar
from streettracker.common import fileio
from streettracker.common.fileio import JsonFile, atomic_write_json, read_json
from streettracker.common.records import BestRead, DvsaLabels, PeopleFile, PlateReadRow, TrackRow
from streettracker.common.session_files import SessionFiles, existing_file

NAME: Final = "ocr_txet"
R = TypeVar("R", bound=PlateReadRow)


def reads(r: PlateReadRow, both: PlateReadRow | BestRead, maybe: TrackRow | None, k: str) -> None:
    r["ocr_txet"]  # wrong
    r.get("ocr_txet")  # wrong
    r.get("ocr_txet", "")  # wrong
    r.get(NAME)  # wrong
    both.get("n_agree")  # wrong: only one of the two has it
    if maybe and maybe.get("class_suspct"):  # wrong
        pass
    r["static_suspct"] = True  # wrong
    r["ocr_text"]
    r.get("static_suspect")
    r.get("ocr_char_probs", None)
    "ocr_txet" in r  # not checked: see the plugin
    both.get("ocr_text")
    r.get(k)


def generic(r: R) -> R:
    r.get("ocr_txet")  # not checked: see the plugin
    row: PlateReadRow = r
    row.get("ocr_txet")  # wrong
    return r


def types(r: PlateReadRow, plain: dict[str, Any]) -> None:
    text: str = r["ocr_text"]  # wrong: it can be None
    conf: float | None = r.get("ocr_conf")
    suspect: bool = r.get("static_suspect", False)
    plain.get("anything")
    "anything" in plain


def files(f: SessionFiles, row: PlateReadRow, plain: Path) -> None:
    for r in f.alpr.read([]):
        r["ocr_txet"]  # wrong
        r["ocr_text"]
    f.alpr.read().append(row)  # wrong: None without a default
    f.alpr.read({})  # wrong: a list is due
    f.alpr.require().get("ocr_text")  # wrong: a list has no fields
    names: list[TrackRow] = f.alpr.read([])  # wrong: other rows
    track: TrackRow = next(f.events.rows())
    if (found := existing_file(f.data)) is not None:
        found.require()[0]["trakc_id"]  # wrong
    f.alpr.write([row])
    f.alpr.write([track])  # wrong: other rows
    f.dvsa_labels.write({"labels": {}, "unknwon": []})  # wrong
    f.events.write([row])  # wrong: other rows
    read_json(f.alpr, [])  # wrong: past its type
    fileio.require_json(f.events)  # wrong: past its type
    atomic_write_json(f.alpr, "anything")  # wrong: past its type
    atomic_write_json(path=f.alpr, obj="anything")  # wrong: past its type
    fileio.atomic_write_text(f.data, "anything")  # wrong: past its type
    read_json(plain, {})
    atomic_write_json(plain, "anything")


def one_or_the_other(path: JsonFile[DvsaLabels] | JsonFile[PeopleFile]) -> None:
    read_json(path)  # wrong: past its type
    path.read()
"""


def test_mypy_refuses_a_name_that_no_such_record_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = pytest.importorskip("mypy.api")
    snippet = tmp_path / "snippet.py"
    snippet.write_text(_CODE, encoding="utf-8")
    monkeypatch.chdir(_REPO)  # the paths in pyproject.toml start there
    out, err, _status = api.run(
        ["--config-file", "pyproject.toml", "--cache-dir", str(tmp_path / "cache"), str(snippet)]
    )
    assert err == ""
    found = {int(n) for n in re.findall(r"snippet\.py:(\d+): error:", out)}
    assert found == _marked_wrong(_CODE), out


def _marked_wrong(code: str) -> set[int]:
    return {n for n, line in enumerate(code.splitlines(), 1) if "# wrong" in line}


# ----------------------------------------------------------------------
# What mypy lets pass, and basedpyright (also in pyproject.toml) doesn't: a
# field that a file can lack, read as if it were always there.

_CAN_LACK = """
from streettracker.common.records import MetaRow, TrackRow
from streettracker.common.session_files import SessionFiles


def reads(r: TrackRow, meta: MetaRow | None) -> None:
    r["main_snap_bboxes_done"]  # wrong
    r["main_snaps"]
    r.get("main_snap_bboxes_done")
    if "main_snap_bboxes_done" in r:
        r["main_snap_bboxes_done"]
    if r.get("class_suspect"):
        r["class_suspect"]  # wrong: only `in` counts as asking first
    if meta and meta["frames_dropped"]:  # wrong
        pass
    r["class_suspect"] = True


def files(f: SessionFiles) -> None:
    for read in f.alpr.read([]):
        read["static_suspect"]  # wrong
        read["ocr_text"]
    [t["entry_point_frac"] for t in f.data.require()]  # wrong
"""


def test_a_field_that_a_file_can_lack_is_not_read_as_if_it_were_there(tmp_path: Path) -> None:
    pytest.importorskip("basedpyright")
    snippet = tmp_path / "snippet.py"
    snippet.write_text(_CAN_LACK, encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, "-m", "basedpyright", str(snippet)],
        cwd=_REPO,  # where pyproject.toml is
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    said = checked.stdout + checked.stderr
    found = {int(n) for n in re.findall(r"snippet\.py:(\d+):\d+ - error:", said)}
    assert found == _marked_wrong(_CAN_LACK), said
