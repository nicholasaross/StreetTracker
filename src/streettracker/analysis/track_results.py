"""What the enrichment commands found out about a session's tracks.

``dvsa-label``, ``alpr-run`` and the classifiers each leave a file beside the
track records, and the vehicle list, the showcase and ``/stats`` join them to
the tracks. Every one of these files is optional. A missing or damaged one says
nothing about any track.
"""

from __future__ import annotations

from typing import Any, overload

from streettracker.common.fileio import JsonFile
from streettracker.common.records import (
    BestRead,
    BodyTypeByTrack,
    BodyTypeTrackRow,
    ColourByTrack,
    ColourTrackRow,
    DvsaLabels,
    DvsaRow,
    MakeByTrack,
    MakeTrackRow,
    PlateRollup,
    TrackReads,
)


def load_dvsa_labels(path: JsonFile[DvsaLabels]) -> dict[str, DvsaRow]:
    """``plate -> row`` from a ``_dvsa_labels.json``.

    A row holds the register's make, model, year, colour, fuel and engine size,
    and the tracks the plate was read on. Plates are in capitals without
    spaces, as the OCR reads are normalised, so the two join directly."""
    payload = path.read()
    labels = payload.get("labels") if isinstance(payload, dict) else None
    return labels if isinstance(labels, dict) else {}


@overload
def load_by_track(path: JsonFile[PlateRollup]) -> dict[int, TrackReads]: ...
@overload
def load_by_track(path: JsonFile[MakeByTrack]) -> dict[int, MakeTrackRow]: ...
@overload
def load_by_track(path: JsonFile[BodyTypeByTrack]) -> dict[int, BodyTypeTrackRow]: ...
@overload
def load_by_track(path: JsonFile[ColourByTrack]) -> dict[int, ColourTrackRow]: ...
def load_by_track(path: JsonFile[Any]) -> dict[int, Any]:
    """``track id -> row`` from one of the ``_by_track.json`` files."""
    rows = path.read({}).get("tracks", [])
    return {int(row["track_id"]): row for row in rows if row.get("track_id") is not None}


def best_reads_by_track(path: JsonFile[PlateRollup]) -> dict[int, BestRead]:
    """``track id -> best plate read`` for the tracks that have one."""
    rows = load_by_track(path)
    return {tid: best for tid, row in rows.items() if (best := row.get("best_preferred"))}
