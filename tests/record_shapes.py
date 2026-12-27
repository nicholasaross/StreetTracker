"""Does a session file hold what ``SessionFiles`` says it does?

mypy trusts the types, and nothing checks them when the code runs. This does,
for the tests, on files that the commands really wrote. It can also check every
session on this PC, which is the thing to do after a change to
``common/records.py``. It only reads, and names fields, never what is in them::

    uv run python -m tests.record_shapes output
"""

from __future__ import annotations

import sys
import types
import typing
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from streettracker.common.fileio import JsonLines
from streettracker.common.session_files import SessionFiles


def _file_types() -> dict[str, Any]:
    """The type of each file, by its name in ``SessionFiles``. For a JSON-lines
    file it is that of the list of its rows."""
    found: dict[str, Any] = {}
    for name, value in vars(SessionFiles).items():
        if isinstance(value, property):
            path = typing.get_type_hints(value.fget)["return"]
            for holds in typing.get_args(path):  # none for the label and the page
                found[name] = list[holds] if typing.get_origin(path) is JsonLines else holds
    return found


FILE_TYPES = _file_types()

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
        path = getattr(SessionFiles(session_dir), name)
        if names or path.is_file():
            found.update(mismatches(path.require(), FILE_TYPES[name], name))
    return found


def assert_files_fit(session_dir: Path, *names: str) -> None:
    """The session has the files ``names``, and they fit their types."""
    assert file_mismatches(session_dir, *names) == set()


def main(output_root: Path) -> int:
    sessions = sorted(d for d in output_root.glob("session_*") if d.is_dir())
    with ProcessPoolExecutor() as pool:
        found = dict(zip(sessions, pool.map(file_mismatches, sessions), strict=True))
    for session_dir, wrong in found.items():
        for line in sorted(wrong):
            print(f"{session_dir.name}: {line}")
    n_wrong = sum(map(bool, found.values()))
    print(f"{len(sessions) - n_wrong} of {len(sessions)} sessions fit the types")
    return 1 if n_wrong or not sessions else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
