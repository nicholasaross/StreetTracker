"""The sessions pulled to this PC: what each one holds, and how far through the
enrichment chain (ALPR -> DVSA -> vehicles -> make/model) it is.

Read-only, from the session folders alone. What the device is recording is
:mod:`streettracker.control.orin`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from streettracker.common.fileio import iter_jsonl, read_json
from streettracker.common.records import MetaRow, TrackRow
from streettracker.common.session_files import SessionFiles
from streettracker.control.orin import parse_session_start
from streettracker.control.read_cache import by_mtime


@dataclass(slots=True)
class SessionInfo:
    label: str
    start_unix: float | None
    end_unix: float | None
    duration_s: float | None
    n_tracks: int
    n_cars: int
    n_persons: int
    n_vehicle_snaps: int  # vehicle_*_main_*.jpg count on disk
    n_person_snaps: int  # person_*_main_*.jpg count on disk
    # Whether the session has its _data.json. A pull of the session the
    # device is still recording doesn't, and enrich refuses it.
    finalised: bool
    # Share of the camera's frames the tracker had no time for, and whether
    # that is enough to warn about. None = recorded before the runtime
    # counted them (2026-12), or not finalised.
    missed_share: float | None
    slow: bool
    # Enrichment progress: which post-process passes have run for this session.
    has_alpr: bool
    # Crop path that produced the ALPR results, from the provenance stamp
    # in <session>_static_plates.json ("fullframe" since 2026-07-28).
    # None = no stamp: either ALPR never ran, or it ran with the pre-
    # fullframe pipeline and needs a re-run to recover R->L reads.
    alpr_crop_mode: str | None
    # How the plate reads' confidence was computed, from the same stamp:
    # "min_char" since the 2026-09-28 fix. None = the read confidences are
    # the old max-over-slots value (~1.0 for everything); run alpr-rescore.
    alpr_ocr_conf: str | None
    # Whether the reads carry the plate-colour check (review E1.3), from the
    # same stamp: "hsv_v1" since 2026-10-04 (alpr-run, or alpr-colour for
    # older sessions). None = not checked; run the platecheck playbook.
    alpr_plate_colour: str | None
    n_dvsa_labels: int  # 0 if dvsa-label hasn't run
    has_vehicles: bool
    has_makemodel: bool
    has_colour: bool
    has_people: bool

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_session_dirs(output_root: Path) -> list[Path]:
    """All ``session_*`` directories under ``output_root``, newest first.

    Session labels are timestamped, so the reverse lexical order is
    newest-to-oldest.
    """
    if not output_root.is_dir():
        return []
    return sorted((p for p in output_root.glob("session_*") if p.is_dir()), reverse=True)


def _count_snaps(session_dir: Path, prefix: str) -> int:
    # Cache by the directory's own mtime: it advances when snaps land (e.g.
    # during a pull), so a still-growing session recounts and a closed one
    # counts once. ``prefix`` is "vehicle" or "person".
    def _do() -> int:
        return sum(1 for _ in session_dir.glob(f"{prefix}_*_main_*.jpg"))

    return by_mtime(session_dir, f"snapcount_{prefix}", _do) or 0


def _track_counts(files: SessionFiles) -> dict[str, Any]:
    """Track totals + time span, parsed once per session (raw JSON, no
    dataclass construction — cheaper and forward-compatible)."""
    data_path = files.data
    events_path = files.events

    def _from_records(records: list[TrackRow]) -> dict[str, Any]:
        starts = [r["time_start_unix"] for r in records if r.get("time_start_unix") is not None]
        ends = [r["time_end_unix"] for r in records if r.get("time_end_unix") is not None]
        return {
            "n_tracks": len(records),
            "n_cars": sum(1 for r in records if r.get("class_name") == "car"),
            "n_persons": sum(1 for r in records if r.get("class_name") == "person"),
            "start_unix": min(starts) if starts else None,
            "end_unix": max(ends) if ends else None,
        }

    if data_path.is_file():

        def _do() -> dict[str, Any]:
            raw = read_json(data_path)
            return _from_records(raw if isinstance(raw, list) else [])

        return by_mtime(data_path, "trackcounts", _do) or _empty_counts()

    if events_path.is_file():

        def _do_ev() -> dict[str, Any]:
            try:
                recs = list(iter_jsonl(events_path, on_torn=lambda _line_number, _exc: None))
            except OSError:
                recs = []
            return _from_records(recs)

        return by_mtime(events_path, "trackcounts", _do_ev) or _empty_counts()

    return _empty_counts()


def _empty_counts() -> dict[str, Any]:
    return {"n_tracks": 0, "n_cars": 0, "n_persons": 0, "start_unix": None, "end_unix": None}


def _dvsa_label_count(files: SessionFiles) -> int:
    path = files.dvsa_labels
    if not path.is_file():
        return 0

    def _do() -> int:
        data = read_json(path)
        labels = data.get("labels") if isinstance(data, dict) else None
        return len(labels) if isinstance(labels, dict) else 0

    return by_mtime(path, "dvsacount", _do) or 0


def alpr_stamp(session_dir: Path, key: str) -> str | None:
    """One provenance stamp from ``<session>_static_plates.json``.

    The sidecar (written by alpr-run since the static filter shipped)
    carries ``crop_mode`` since 2026-07-28 and ``ocr_conf`` since
    2026-09-28 (also added by ``alpr-rescore``). Returns the stamp string,
    or ``None`` when the sidecar or stamp is absent -- i.e. the session's
    ALPR predates that change.
    """
    path = SessionFiles(session_dir).static_plates
    if not path.is_file():
        return None

    def _do() -> str | None:
        data = read_json(path)
        value = data.get(key) if isinstance(data, dict) else None
        return value if isinstance(value, str) else None

    return by_mtime(path, f"stamp_{key}", _do)


# The classifier commands write the stamp first, so it sits in the file's
# first few hundred bytes.
_GUARD_STAMP_HEAD = 4096


def guard_stamp(by_track_path: Path) -> dict[str, Any] | None:
    """The ``stationary_guard`` stamp of a classifier's per-track file
    (``makemodel`` / ``bodytype`` / ``colour``): the stationary-vehicle
    guard's thresholds when its results were made, or ``None`` for a file
    made before the guard (2026-11-14) or without it.

    Only the head of the file is read: parsing every session's three files
    whole took 2 s, and the panel asks while it builds a playbook.
    """

    def _do() -> dict[str, Any] | None:
        try:
            with by_track_path.open(encoding="utf-8") as f:
                head = f.read(_GUARD_STAMP_HEAD)
        except (OSError, ValueError):
            return None
        at = head.find('"stationary_guard"')
        colon = head.find(":", at) if at >= 0 else -1
        if colon < 0:
            return None
        try:
            value, _end = json.JSONDecoder().raw_decode(head[colon + 1 :].lstrip())
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    stamp: dict[str, Any] | None = by_mtime(by_track_path, "guard_stamp", _do)
    return stamp


# A session that missed this share of the camera's frames ran slow. Going by
# their frame rates, the 21 sessions before the reboot of 2026-06-28 freed the
# Orin's clocks missed about 1 % or less, and 45 of the 46 since missed 4-12 %
# (the other was mostly in IR mode, where nothing is inferred).
SLOW_MISSED_SHARE = 0.03
# Unless it missed no more frames than a start can cost: 30 to 59 in the ten
# sessions that counted them by 2026-12-27, because the camera sends them while
# the tracker still loads its model. In a session of a minute that is over 3 %.
START_COSTS_FRAMES = 100


def missed_share(meta: MetaRow | None) -> float | None:
    """Share of the camera's frames the tracker had no time for, from a
    session's ``_meta.json``; ``None`` when it doesn't say."""
    if not isinstance(meta, dict):
        return None
    dropped = meta.get("frames_dropped")
    if dropped is None:
        return None
    sent = meta.get("frames_processed", 0) + dropped
    return dropped / sent if sent else None


def ran_slow(meta: MetaRow | None) -> bool:
    """Whether a session's ``_meta.json`` says that the tracker fell behind the
    camera, which the panel warns about."""
    share = missed_share(meta)
    if meta is None or share is None or (meta["frames_dropped"] or 0) <= START_COSTS_FRAMES:
        return False
    return share >= SLOW_MISSED_SHARE


def session_info(session_dir: Path) -> SessionInfo:
    """Build a :class:`SessionInfo` for one ``session_*`` directory."""
    label = session_dir.name
    files = SessionFiles(session_dir)
    counts = _track_counts(files)
    start = counts["start_unix"]
    end = counts["end_unix"]
    # Prefer the meta's recorded session start (the true t0) over the first
    # finalised track; fall back to the label timestamp.
    meta_path = files.meta
    meta: MetaRow | None = by_mtime(meta_path, "metastart", lambda: read_json(meta_path))
    if isinstance(meta, dict) and meta.get("session_start_unix") is not None:
        start = float(meta["session_start_unix"])
    if start is None:
        start = parse_session_start(label)

    duration = (end - start) if (start is not None and end is not None and end >= start) else None

    return SessionInfo(
        label=label,
        start_unix=start,
        end_unix=end,
        duration_s=duration,
        n_tracks=counts["n_tracks"],
        n_cars=counts["n_cars"],
        n_persons=counts["n_persons"],
        n_vehicle_snaps=_count_snaps(session_dir, "vehicle"),
        n_person_snaps=_count_snaps(session_dir, "person"),
        finalised=files.data.is_file(),
        missed_share=missed_share(meta),
        slow=ran_slow(meta),
        has_alpr=files.alpr_by_track.is_file(),
        alpr_crop_mode=alpr_stamp(session_dir, "crop_mode"),
        alpr_ocr_conf=alpr_stamp(session_dir, "ocr_conf"),
        alpr_plate_colour=alpr_stamp(session_dir, "plate_colour"),
        n_dvsa_labels=_dvsa_label_count(files),
        has_vehicles=files.vehicles.is_file(),
        has_makemodel=files.makemodel_by_track.is_file(),
        has_colour=files.colour_by_track.is_file(),
        has_people=files.people.is_file(),
    )


def list_local_sessions(output_root: Path) -> list[SessionInfo]:
    return [session_info(d) for d in discover_session_dirs(output_root)]
