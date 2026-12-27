"""Does a session file hold what ``common.records`` says it does?

mypy trusts the types, and nothing checks them when the code runs. This does,
for the tests, on files that the commands really wrote."""

from __future__ import annotations

import json
import types
import typing
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from streettracker.common import records
from streettracker.common.session_files import SessionFiles

#: The type of each file that has one, by its name in ``SessionFiles``.
FILE_TYPES: dict[str, Any] = {
    "data": list[records.TrackRow],
    "meta": records.MetaRow,
    "alpr": list[records.PlateReadRow],
    "alpr_by_track": records.PlateRollup,
    "static_plates": records.PlateStamps,
    "dvsa_labels": records.DvsaLabels,
    "makemodel": list[records.MakeSnapRow],
    "makemodel_by_track": list[records.MakeTrackRow],
    "bodytype": list[records.BodyTypeSnapRow],
    "bodytype_by_track": list[records.BodyTypeTrackRow],
    "colour": list[records.ColourSnapRow],
    "colour_by_track": list[records.ColourTrackRow],
    "people": records.PeopleFile,
    "events": list[records.TrackRow],
    "trajectories": list[records.TrajectoryRow],
}

_HINTS: dict[Any, dict[str, Any]] = {}


def mismatches(value: Any, expected: Any, where: str = "") -> Iterator[str]:
    """Every place where ``value`` isn't what ``expected`` says, without the
    value itself."""
    if expected is Any:
        return
    if typing.is_typeddict(expected):
        yield from _record_mismatches(value, expected, where)
        return
    origin, args = typing.get_origin(expected), typing.get_args(expected)
    if origin in (typing.Union, types.UnionType):
        if not any(next(mismatches(value, arg), None) is None for arg in args):
            # Inside the one real alternative of "X | None" the place is known.
            real = [arg for arg in args if arg is not type(None)]
            if value is not None and len(real) == 1:
                yield from mismatches(value, real[0], where)
            else:
                yield f"{where}: {type(value).__name__}, not {expected}"
    elif origin is list:
        if not isinstance(value, list):
            yield f"{where}: {type(value).__name__}, not a list"
            return
        for item in value:
            yield from mismatches(item, args[0], f"{where}[]")
    elif origin is dict:
        if not isinstance(value, dict):
            yield f"{where}: {type(value).__name__}, not a dict"
            return
        for item in value.values():
            yield from mismatches(item, args[1], f"{where}{{}}")
    else:
        # JSON has one kind of number, and Python calls a bool an int.
        kinds = (int, float) if expected is float else (expected,)
        if not isinstance(value, kinds) or (isinstance(value, bool) and expected is not bool):
            yield f"{where}: {type(value).__name__}, not {expected.__name__}"


def _record_mismatches(value: Any, expected: Any, where: str) -> Iterator[str]:
    if not isinstance(value, dict):
        yield f"{where}: {type(value).__name__}, not a record"
        return
    if expected not in _HINTS:
        _HINTS[expected] = typing.get_type_hints(expected)
    hints = _HINTS[expected]
    for name in expected.__required_keys__ - value.keys():
        yield f"{where}.{name}: missing"
    for name, item in value.items():
        if name in hints:
            yield from mismatches(item, hints[name], f"{where}.{name}")
        else:
            yield f"{where}.{name}: no such field in {expected.__name__}"


def file_mismatches(session_dir: Path, *names: str) -> set[str]:
    """What is wrong in the session's files ``names``, or in all it has."""
    found: set[str] = set()
    for name in names or FILE_TYPES:
        expected = FILE_TYPES[name]
        path: Path = getattr(SessionFiles(session_dir), name)
        if not names and not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            value: Any = [json.loads(line) for line in text.splitlines()]
        else:
            value = json.loads(text)
            if name in ("makemodel_by_track", "bodytype_by_track", "colour_by_track"):
                value = value["tracks"]  # beside the guard's stamp, which no type covers
        found.update(mismatches(value, expected, name))
    return found


def assert_files_fit(session_dir: Path, *names: str) -> None:
    """The session has the files ``names``, and they fit their types."""
    assert file_mismatches(session_dir, *names) == set()
