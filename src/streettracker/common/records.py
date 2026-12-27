"""What one record of each session file holds, for the type checker.

A session's files are JSON, so in the code a record is a plain dictionary. The
types here name its fields. They change nothing when the code runs, but
``mypy`` then refuses a field name that no such record has, in ``row["x"]``
and, through ``scripts/mypy_session_files.py``, in ``row.get("x")``. It doesn't
look at ``"x" in row``: use ``.get`` unless ``None`` and absent differ. The
plugin's docstring lists what else it can't see.

:class:`~streettracker.common.session_files.SessionFiles` says which of the
types each file holds, so what is read from a file has its type already::

    for read in files.alpr.read([]):  # each a PlateReadRow

A type has up to two parts. The fields of the first are in every file. Those of
the second part (``total=False``) came with a later version, or are written
only when they apply, so a reader has to allow for their absence: ``row["x"]``
would fail on an older session. mypy lets that pass, and ``basedpyright``, which
CI runs for this one thing, doesn't. When a record gains a field, add it to the
second part, and to ``docs/session_files.md``.

The types describe what the commands write, and the tests of each command check
its files against them (``tests/record_shapes.py``, which can also check the
sessions on this PC). A damaged or hand-edited file can hold anything, so a
reader that has to survive one still checks.
"""

from __future__ import annotations

from typing import Any, TypedDict

# ----------------------------------------------------------------------
# The tracker's own files
# ----------------------------------------------------------------------


class _TrackRow(TypedDict):
    track_id: int
    class_id: int
    class_name: str
    time_start: str
    time_end: str
    time_start_unix: float
    time_end_unix: float
    time_start_s: float
    time_end_s: float
    duration_visible: float
    direction: str
    speed_px_s: float
    color: str
    lane: str
    avg_confidence: float
    displacement_px: float
    net_displacement_px: float
    num_detections: int
    asset_prefix: str
    main_snaps: list[int]


class TrackRow(_TrackRow, total=False):
    """One track, in ``_data.json`` and ``_events.jsonl``: a
    :class:`~streettracker.common.schema.TrackRecord` as JSON. The fields are
    described there."""

    main_snap_bboxes: list[list[int] | None] | None
    main_snap_bboxes_done: list[list[int] | None] | None
    main_snap_fire_unix: list[float | None] | None
    main_snap_done_unix: list[float | None] | None
    make: str | None
    model: str | None
    year: int | None
    make_model_source: str | None
    class_suspect: bool
    entry_point_frac: list[float] | None
    exit_point_frac: list[float] | None


class TrajectoryRow(TypedDict):
    """One track in ``_trajectories.jsonl``: its box over time, thinned out."""

    track_id: int
    t0_unix: float
    points: list[list[float]]  # [seconds after t0_unix, x1, y1, x2, y2]


class IREventRow(TypedDict):
    """One change to or from infrared mode, in ``_ir_events.jsonl``."""

    event: str  # "start" or "end"
    unix: float
    iso: str


class IRPeriodRow(TypedDict):
    """One :class:`~streettracker.common.schema.IRPeriod` as JSON."""

    start: str
    end: str
    duration_s: float


class DeviceClocksRow(TypedDict):
    """A :class:`~streettracker.common.schema.DeviceClocks` as JSON."""

    gpu_min_mhz: int
    gpu_max_mhz: int
    power_mode: int | None


class _MetaRow(TypedDict):
    session_label: str
    session_start_unix: float
    frames_processed: int
    pipe_fps: float
    avg_infer_ms: float
    ir_periods: list[IRPeriodRow]
    snap_stats: dict[str, Any] | None


class MetaRow(_MetaRow, total=False):
    """``_meta.json``: a :class:`~streettracker.common.schema.SessionMeta` as
    JSON, with the notes that a repair leaves."""

    frame_size: list[int] | None
    frames_dropped: int | None
    device_clocks: DeviceClocksRow | None
    frame_times: dict[str, dict[str, float | int]] | None
    # Rebuilt after a power cut (``common.recover``).
    recovered: dict[str, Any]
    # The session's times were corrected by hand (one session, 2026-10-23).
    clock_corrected: dict[str, Any]


# ----------------------------------------------------------------------
# Plate reading
# ----------------------------------------------------------------------


class _PlateReadRow(TypedDict):
    image: str
    image_path: str
    track_id: int
    snap_index: int
    class_name: str
    pipeline: str
    # ``None`` from here on when no plate was found in the snap.
    det_bbox: list[int] | None
    det_conf: float | None
    ocr_text: str | None
    ocr_raw: str | None
    ocr_conf: float | None
    canonical_uk_shape: bool | None
    crop_path: str | None
    pipeline_ms: float
    error: str | None


class PlateReadRow(_PlateReadRow, total=False):
    """One 4K snap in ``_alpr.json``
    (:meth:`~streettracker.analysis.alpr.base.PlateResult.to_json`)."""

    ocr_char_probs: list[float] | None  # from 2026-09-28
    plate_colour: str  # yellow / white / mono / unsure, for a read with a saved crop
    # The rest are there only when they are true.
    static_suspect: bool
    colour_suspect: bool
    bottom_retry: bool


class _BestRead(TypedDict):
    track_id: int
    snap_index: int
    image: str
    ocr_text: str
    ocr_conf: float | None
    det_conf: float | None


class BestRead(_BestRead, total=False):
    """The read that stands for a track: its most confident one that isn't
    suspect."""

    canonical_uk_shape: bool | None
    ocr_char_probs: list[float] | None
    n_agree: int  # the track's other snaps that read the same


class ConsensusRead(TypedDict):
    """A plate voted character by character from all of a track's reads."""

    ocr_text: str
    ocr_conf: float
    n_reads_used: int
    n_reads_total: int
    best_snap_index: int
    best_image: str


class _TrackReads(TypedDict):
    track_id: int


class TrackReads(_TrackReads, total=False):
    """One track in ``_alpr_by_track.json``."""

    best_preferred: BestRead
    consensus_preferred: ConsensusRead


class PlateRollup(TypedDict):
    """``_alpr_by_track.json``."""

    tracks: list[TrackReads]


class StaticSpot(TypedDict):
    """A place in the picture where a plate stood still."""

    cx: float
    cy: float
    n_dets: int
    n_tracks: int
    width_px: float
    source: str
    texts: list[str]


class PlateStamps(TypedDict, total=False):
    """``_static_plates.json``: the plates that stand still, and the stamps
    that say which of the later fixes the session's reads have."""

    generated_at: str
    spots: list[StaticSpot]
    n_suspect_reads: int
    crop_mode: str
    ocr_conf: str
    ocr_rescored_at: str
    plate_colour: str


# ----------------------------------------------------------------------
# DVSA labels
# ----------------------------------------------------------------------


class DvsaRow(TypedDict):
    """What the register says of one plate, and the tracks it was read on."""

    plate: str
    plate_conf: float
    track_ids: list[int]
    make: str | None
    model: str | None
    year: int | None
    primary_colour: str | None
    fuel_type: str | None
    engine_size_cc: int | None
    looked_up_at: str


class _DvsaLabels(TypedDict):
    labels: dict[str, DvsaRow]
    unknown: list[str]
    skipped_non_canonical: list[str]


class DvsaLabels(_DvsaLabels, total=False):
    """``_dvsa_labels.json``."""

    session: str
    labelled_at: str
    n_high_conf_plates: int
    conf_threshold: float  # from 2026-09-28
    plate_gate: dict[str, Any]  # from 2026-10-04
    n_labelled: int
    n_unknown: int
    n_skipped_non_canonical: int


# ----------------------------------------------------------------------
# The classifiers
# ----------------------------------------------------------------------


class VehicleBoxes(TypedDict):
    """``_vehicle_boxes.json``: every vehicle found in each 4K snap. A cache,
    of use only to a detector with the same settings."""

    params: dict[str, Any]
    boxes: dict[str, list[list[float]]]  # by snap: [x1, y1, x2, y2, confidence]


class _SnapRow(TypedDict):
    track_id: int
    snap_index: int
    image: str
    has_bbox: bool
    crop_source: str | None


class SnapRow(_SnapRow, total=False):
    """What every classifier's row for one snap starts with."""

    box: list[int] | None  # the crop, in snap pixels; from 2026-11-15


class MakeCandidate(TypedDict):
    """One of the likeliest makes. The network predicts the make alone, so
    ``model`` and ``year`` are ``None``."""

    make: str
    model: str | None
    year: int | None
    conf: float


class MakeSnapRow(SnapRow):
    """One snap in ``_makemodel.json``."""

    top_k: list[MakeCandidate]  # likeliest first; empty without a crop


class BodyTypeSnapRow(SnapRow):
    """One snap in ``_bodytype.json``."""

    body_type: str | None
    conf: float | None


class ColourSnapRow(SnapRow):
    """One snap in ``_colour.json``."""

    colour: str | None
    conf: float | None


class _VotedRow(TypedDict):
    track_id: int
    conf: float
    n_high_conf_reads: int
    n_reads: int


class MakeTrackRow(_VotedRow):
    """One track in ``_makemodel_by_track.json``. ``None`` when no snap was
    confident enough; ``conf`` is kept."""

    make: str | None
    model: str | None
    year: int | None


class BodyTypeTrackRow(_VotedRow):
    """One track in ``_bodytype_by_track.json``."""

    body_type: str | None


class ColourTrackRow(_VotedRow):
    """One track in ``_colour_by_track.json``."""

    colour: str | None
    colour_source: str


class _ByTrack(TypedDict, total=False):
    # The stationary-vehicle guard's thresholds, when it was on; from 2026-11-14.
    stationary_guard: dict[str, Any]


class MakeByTrack(_ByTrack):
    """``_makemodel_by_track.json``."""

    tracks: list[MakeTrackRow]


class BodyTypeByTrack(_ByTrack):
    """``_bodytype_by_track.json``."""

    tracks: list[BodyTypeTrackRow]


class ColourByTrack(_ByTrack):
    """``_colour_by_track.json``."""

    tracks: list[ColourTrackRow]


# ----------------------------------------------------------------------
# People
# ----------------------------------------------------------------------


class PersonRow(TypedDict):
    """One person track in ``_people.json``: a
    :class:`~streettracker.analysis.people.PersonTrack` as JSON."""

    track_id: int
    time_start: str
    time_end: str
    time_start_unix: float
    time_end_unix: float
    direction: str
    duration_visible: float
    speed_px_s: float
    speed_m_s: float | None
    num_detections: int
    kind: str
    dog_walker: bool
    walk_id: int
    dog_track_ids: list[int]
    bicycle_track_ids: list[int]
    color: str
    round_trip_id: int | None
    door_origin: str


class PeopleSummary(TypedDict):
    """The counts at the head of ``_people.json``."""

    n_person_tracks: int
    walkers: int
    joggers: int
    cyclists: int
    dog_walkers: int
    n_dog_tracks: int
    n_dogs_paired: int
    n_bicycle_tracks: int
    n_bicycles_paired: int
    n_suspect_excluded: int
    walks: int
    n_split_merged: int
    round_trips: int
    round_trips_chance: int | None
    away_minutes_median: float | None
    own_trips: int | None


class PeopleFile(TypedDict):
    """``_people.json``. Its fields came one by one, but the command has been
    run again on every session since, so all of them are in every file.
    ``/stats`` still copes with the older ones."""

    session: str
    params: dict[str, Any]
    summary: PeopleSummary
    people: list[PersonRow]
