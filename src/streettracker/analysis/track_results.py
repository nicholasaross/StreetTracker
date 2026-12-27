"""What the enrichment commands found out about a session's tracks.

``dvsa-label``, ``alpr-run`` and the classifiers each leave a file beside the
track records, and the vehicle list, the showcase and ``/stats`` join them to
the tracks. Every one of these files is optional. A missing or damaged one says
nothing about any track.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from streettracker.common.fileio import read_json
from streettracker.common.records import DvsaRow


def load_dvsa_labels(path: Path) -> dict[str, DvsaRow]:
    """``plate -> row`` from a ``_dvsa_labels.json``.

    A row holds the register's make, model, year, colour, fuel and engine size,
    and the tracks the plate was read on. Plates are in capitals without
    spaces, as the OCR reads are normalised, so the two join directly."""
    payload = read_json(path)
    labels = payload.get("labels") if isinstance(payload, dict) else None
    return labels if isinstance(labels, dict) else {}


def load_by_track(path: Path) -> dict[int, Any]:
    """``track id -> row`` from one of the ``_by_track.json`` files. The caller
    names the type of the rows, which depends on the file."""
    payload = read_json(path)
    rows = payload.get("tracks", []) if isinstance(payload, dict) else []
    return {int(row["track_id"]): row for row in rows if row.get("track_id") is not None}
