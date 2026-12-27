"""Apply the DVSA MOT label harvest to a session's per-track records.

``streettracker dvsa-label`` harvests ``<session>_dvsa_labels.json``
(plate -> make/model/year, each label carrying the ``track_ids`` it
resolved to). This pass folds those labels back onto the per-track
records: every car track whose plate was DVSA-labelled gets ``make`` /
``model`` / ``year`` + ``make_model_source="dvsa"`` written into
``<session>_events.jsonl`` and ``<session>_data.json`` (atomic).

The per-vehicle view already joins the harvest at aggregation time
(``streettracker vehicles``); this is the per-track counterpart so
``data.json`` (and any per-track consumer / dashboard) carries
make/model too.

Local + cheap (no API calls) and idempotent -- re-run any time the harvest
changes. A track the harvest no longer labels (its read fell below the plate
gate, or became a parked-car beacon) has its ``"dvsa"`` make/model cleared,
so a stricter gate reaches the per-track records too. Fields from any other
source are left alone.

    streettracker dvsa-apply <session_dir>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from streettracker.common.fileio import atomic_write_text, require_json, require_jsonl
from streettracker.common.records import DvsaLabels, TrackRow
from streettracker.common.session_files import SessionFiles, existing_file


class _Car(TypedDict):
    """What the harvest adds to a track's record."""

    make: str | None
    model: str | None
    year: int | None


@dataclass(slots=True)
class ApplyStats:
    """What an apply pass touched."""

    records_total: int = 0
    cars_total: int = 0
    cars_labelled: int = 0
    cars_cleared: int = 0
    track_ids_available: int = 0


def _track_label_map(payload: DvsaLabels) -> dict[int, _Car]:
    """Invert the plate-keyed harvest into ``track_id -> {make,model,year}``
    via each label row's ``track_ids`` list. dvsa-label groups tracks by
    exact plate string, so a track maps to at most one label -- no fuzzy
    ambiguity at the per-track level."""
    out: dict[int, _Car] = {}
    for row in (payload.get("labels") or {}).values():
        info: _Car = {
            "make": row.get("make") or None,
            "model": row.get("model") or None,
            "year": row.get("year"),
        }
        for tid in row.get("track_ids") or []:
            out[int(tid)] = info
    return out


def apply_dvsa_labels(session_dir: Path) -> ApplyStats:
    """Write make/model/year onto the session's car records from the DVSA
    harvest, rewriting ``*_events.jsonl`` + ``*_data.json`` atomically.

    Car tracks the harvest doesn't label lose a ``"dvsa"`` make/model
    written by an earlier pass. A missing or unparseable harvest is a
    no-op (zeroed stats, no file touched): it must not wipe labels. Raises
    ``FileNotFoundError`` only when the harvest labels tracks but the
    session has no ``*_events.jsonl`` to rewrite.
    """
    files = SessionFiles(session_dir)
    labels_path = existing_file(files.dvsa_labels)
    payload: DvsaLabels | None = None
    if labels_path is not None:
        try:
            payload = require_json(labels_path)
        except json.JSONDecodeError:
            payload = None
    if not isinstance(payload, dict):
        return ApplyStats()
    tmap = _track_label_map(payload)

    jsonl_path = existing_file(files.events)
    if jsonl_path is None:
        if not tmap:
            return ApplyStats()
        raise FileNotFoundError(f"No *_events.jsonl in {session_dir}")
    data_path = existing_file(files.data)

    records: list[TrackRow] = require_jsonl(jsonl_path)
    stats = ApplyStats(records_total=len(records), track_ids_available=len(tmap))
    for r in records:
        if r.get("class_name") != "car":
            continue
        stats.cars_total += 1
        info = tmap.get(int(r["track_id"]))
        if info is None:
            if r.get("make_model_source") == "dvsa":
                r["make"] = r["model"] = r["year"] = None
                r["make_model_source"] = None
                stats.cars_cleared += 1
            continue
        r["make"] = info["make"]
        r["model"] = info["model"]
        r["year"] = info["year"]
        r["make_model_source"] = "dvsa"
        stats.cars_labelled += 1

    lines = [json.dumps(r, separators=(",", ":")) for r in records]
    atomic_write_text(jsonl_path, "\n".join(lines) + ("\n" if lines else ""))
    if data_path is not None:
        atomic_write_text(data_path, json.dumps(records, indent=2))
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="streettracker dvsa-apply",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("session_dir", type=Path, help="closed session directory")
    args = parser.parse_args(argv)

    session_dir: Path = args.session_dir
    if not session_dir.is_dir():
        print(f"[dvsa-apply] not a directory: {session_dir}")
        return 1
    if existing_file(SessionFiles(session_dir).dvsa_labels) is None:
        print(
            f"[dvsa-apply] no *_dvsa_labels.json in {session_dir} -- run "
            f"`streettracker dvsa-label {session_dir}` first."
        )
        return 2

    stats = apply_dvsa_labels(session_dir)
    print(
        f"[dvsa-apply] {stats.cars_labelled}/{stats.cars_total} car tracks "
        f"labelled from {stats.track_ids_available} DVSA-mapped track ids, "
        f"{stats.cars_cleared} stale label(s) cleared "
        f"-> make/model/year written to events.jsonl + data.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
