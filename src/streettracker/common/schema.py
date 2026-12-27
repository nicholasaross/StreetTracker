"""Track record + session metadata dataclasses.

These are the canonical schemas — used by the device runtime when writing
session output, and by analysis tools when reading it. Field set ported
verbatim from NanoTracker's `compute_attributes()` return dict so existing
sessions remain parseable.

Records are JSON-serialised via `to_json_dict()` / `from_json_dict()` to
keep the wire format stable across Python version bumps. We don't pickle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, cast

from streettracker.common.records import IRPeriodRow, MetaRow, TrackRow

#: ``TrackRecord.direction``, as every session file spells it.
LEFT_TO_RIGHT = "left to right"
RIGHT_TO_LEFT = "right to left"
OPPOSITE_DIRECTION = {LEFT_TO_RIGHT: RIGHT_TO_LEFT, RIGHT_TO_LEFT: LEFT_TO_RIGHT}

# ----------------------------------------------------------------------
# Track record (one per finalized track)
# ----------------------------------------------------------------------


@dataclass(slots=True)
class TrackRecord:
    """One finalized track. Written as a single JSONL line and folded into
    the session's `_data.json` array at finalize time.

    Fields:
        identity:  track_id, class_id, class_name, asset_prefix
        time:      time_start[/end][/_unix][/_s], duration_visible
        motion:    direction, speed_px_s, displacement_px, net_displacement_px, lane
        detection: avg_confidence, num_detections
        attrs:     color, make/model/year (off-device DVSA/CNN enrichment)
        assets:    main_snaps (list of int N values whose _main_N.jpg landed)
                   main_snap_bboxes (parallel list of sub-stream bboxes at fire time)
                   main_snap_fire_unix / main_snap_done_unix (parallel snap timing)
    """

    track_id: int
    class_id: int
    class_name: str
    time_start: str  # ISO-local with tz offset
    time_end: str
    time_start_unix: float
    time_end_unix: float
    time_start_s: float  # seconds since session start
    time_end_s: float
    duration_visible: float
    direction: str  # LEFT_TO_RIGHT | RIGHT_TO_LEFT
    speed_px_s: float
    color: str  # see common.color.vote_color()
    lane: str  # "top" | "middle" | "bottom"
    avg_confidence: float
    displacement_px: float
    net_displacement_px: float
    num_detections: int
    asset_prefix: str = "vehicle"  # "vehicle" | "person"
    main_snaps: list[int] = field(default_factory=list)
    # Parallel to ``main_snaps``: the BotSORT-tracked sub-stream bbox at
    # the moment that snap was fired, as ``[x1, y1, x2, y2]`` in
    # sub-stream pixel coords (matches the resolution in
    # ``SessionMeta.frame_size``). ``None`` per element if the runtime
    # didn't capture a bbox for that snap; outer ``None`` for older
    # sessions written before the field existed. Analysis-side ALPR
    # uses these to pre-crop the 4K snap to the *tracked* vehicle
    # (vs the largest in frame); eliminates the parked-car aliasing
    # surfaced by the 2026-05-25 soak re-run. See
    # :func:`streettracker.device.runtime._fire_snap`.
    main_snap_bboxes: list[list[int] | None] | None = None
    # Parallel to ``main_snaps``: the tracked bbox re-captured when the
    # snap's HTTP task COMPLETED (the 4K image is exposed near response
    # time, ~0.7-1.3 s after the fire decision -- Step 16 measured 96 %
    # of R→L read failures as the car exiting its fire-time bbox in
    # that gap). Where present this is the car's true position in the
    # saved image; offline hint resolution prefers it over
    # ``main_snap_bboxes``. ``None`` for sessions written before the
    # field existed.
    main_snap_bboxes_done: list[list[int] | None] | None = None
    # Parallel to ``main_snaps``: wall-clock unix time when the runtime
    # decided to fire that snap, and when its JPEG finished writing to disk
    # (the same span ``snap_stats`` latency measures). With the per-track
    # trajectory in ``{session}_trajectories.jsonl`` these let analysis fit
    # when the 4K image was actually exposed relative to the sub-stream
    # track (review E1.5(c)), instead of assuming the done-bbox is where the
    # car sits in the image. ``None`` per element if not recorded; outer
    # ``None`` for tracks without snaps and sessions before 2026-10-04.
    main_snap_fire_unix: list[float | None] | None = None
    main_snap_done_unix: list[float | None] | None = None
    # Make/model/year enrichment, filled OFF-DEVICE by a post-process
    # pass (never the live runtime). ``make_model_source`` is "dvsa"
    # when set from the DVSA MOT harvest (``streettracker dvsa-apply``);
    # "cnn" is reserved for a classifier's prediction, which nothing writes
    # here yet. All None on a freshly-finalised track and on sessions
    # written before the fields.
    make: str | None = None
    model: str | None = None
    year: int | None = None
    make_model_source: str | None = None
    # Kinematics guardrail (set at finalize by ``compute_attributes``):
    # True when the voted class is contradicted by the track's bbox
    # geometry -- today, a "person" whose median bbox is car-shaped
    # (w/h >= 1.5; measured person p99 = 0.82, rider max = 1.44, car
    # p25 = 1.40 on six 2026-06/07 soaks). YOLO is *consistently* wrong
    # on some parked cars, so the class vote can't defend against it
    # (PR #23 covers stray frames, not persistent errors). Suspect
    # tracks keep their voted class + assets but are excluded from
    # people analytics (web/stats.py, analysis/people.py). False on
    # sessions written before the field existed.
    class_suspect: bool = False
    # Track entry/exit position: the first and last detection centroid as
    # fractional ``[x, y]`` in ``[0, 1]`` of the inference frame (see
    # ``SessionMeta.frame_size``). Unlike ``main_snap_bboxes`` (mid-band,
    # snap-fire only, ~67 % of person tracks) these mark where the track
    # actually entered and left the view, for every track. Enables
    # door-origin walk detection (a walk that starts/ends in an
    # operator-marked door zone). ``None`` on sessions written before the
    # field existed -- door-origin analysis skips those.
    entry_point_frac: list[float] | None = None
    exit_point_frac: list[float] | None = None

    def to_json_dict(self) -> TrackRow:
        return cast("TrackRow", asdict(self))

    @classmethod
    def from_json_dict(cls, d: Mapping[str, Any]) -> TrackRecord:
        # Tolerate extra fields (forward compatibility with future analysers
        # that add columns). Drop unknown keys silently.
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


# ----------------------------------------------------------------------
# Session metadata
# ----------------------------------------------------------------------


@dataclass(slots=True)
class IRPeriod:
    """A stretch of frames in which IR/night mode was active and inference
    was paused. Persisted so analysis can tell 'no traffic this hour' apart
    from 'we were asleep'."""

    start: str  # ISO local
    end: str
    duration_s: float

    def to_json_dict(self) -> IRPeriodRow:
        return cast("IRPeriodRow", asdict(self))


@dataclass(slots=True)
class DeviceClocks:
    """What the Jetson's GPU clock may do: its limits, in MHz.

    The Jetson lowers its CPU, GPU and memory clocks when it isn't busy.
    ``jetson_clocks`` locks all three at the top of the power mode's range,
    until the next reboot or change of power mode. The GPU's limits show
    which of the two it is.
    """

    gpu_min_mhz: int
    gpu_max_mhz: int
    power_mode: int | None = None  # nvpmodel's mode number, None if not known

    @classmethod
    def from_hz(cls, low: str, high: str, *, power_mode: int | None = None) -> DeviceClocks:
        """From the text of the kernel's ``min_freq`` and ``max_freq``.
        Raises ``ValueError`` when either isn't a number."""
        return cls(int(low) // 1_000_000, int(high) // 1_000_000, power_mode)

    @property
    def locked(self) -> bool:
        return self.gpu_min_mhz == self.gpu_max_mhz


@dataclass(slots=True)
class SessionMeta:
    session_label: str
    session_start_unix: float
    frames_processed: int = 0
    pipe_fps: float = 0.0
    # Mean time of detection and tracking per frame. In a session without
    # ``frame_times`` it is a moving average of about its last second instead.
    avg_infer_ms: float = 0.0
    ir_periods: list[IRPeriod] = field(default_factory=list)
    # Reolink snapshot stats: counters + fire-latency percentiles + the
    # frame-count where the blur gate suppressed a fire. ``None`` when
    # the session ran with the snapshotter disabled (``batch`` mode,
    # or ``snapshot.enabled=False`` in config). Otherwise a flat dict --
    # see :meth:`ReolinkSnapshotter.latency_summary` and
    # ``streettracker.device.runtime.build_session_meta`` for the
    # exact keys. Surfaced here so a multi-day soak's ``_meta.json``
    # carries the data needed to tune trigger placement post-cutover
    # without parsing the journal.
    snap_stats: dict[str, Any] | None = None
    # Sub-stream frame size ``[width, height]`` (typically `[896, 512]`
    # for the Reolink sub-stream we drive inference from). Captured at
    # session start. ``None`` for older sessions written before the
    # field existed. Analysis tools use this together with
    # :attr:`TrackRecord.main_snap_bboxes` to scale per-snap bboxes
    # from the sub-stream coord system into the 4K snap coords (each
    # snap's actual pixel size is read from the JPEG at load time, so
    # different mainstream resolutions are handled transparently).
    frame_size: list[int] | None = None
    # Frames the camera sent that the tracker had no time for, because it was
    # still busy with earlier ones. ``frames_processed`` leaves them out.
    # ``None`` for sessions recorded before they were counted (2026-12).
    frames_dropped: int | None = None
    # The clock limits when the session started. ``None`` away from a Jetson
    # and for sessions recorded before 2026-12.
    device_clocks: DeviceClocks | None = None
    # How long frames took, over the whole session: ``{part: {n, p50_ms,
    # p90_ms, max_ms, mean_ms}}``. The parts are described in
    # ``streettracker.device.frame_times.FrameTimes``. ``None`` when nothing
    # was inferred and for sessions recorded before it was measured (2026-12).
    frame_times: dict[str, dict[str, float | int]] | None = None

    def to_json_dict(self) -> MetaRow:
        # asdict() recurses dataclasses; ir_periods is already in dict form.
        return cast("MetaRow", asdict(self))

    @classmethod
    def from_json_dict(cls, d: MetaRow) -> SessionMeta:
        ir = [IRPeriod(**p) for p in d.get("ir_periods", [])]
        clocks = d.get("device_clocks")
        return cls(
            session_label=d["session_label"],
            session_start_unix=d["session_start_unix"],
            frames_processed=d.get("frames_processed", 0),
            pipe_fps=d.get("pipe_fps", 0.0),
            avg_infer_ms=d.get("avg_infer_ms", 0.0),
            ir_periods=ir,
            snap_stats=d.get("snap_stats"),
            frame_size=d.get("frame_size"),
            frames_dropped=d.get("frames_dropped"),
            device_clocks=DeviceClocks(**clocks) if clocks else None,
            frame_times=d.get("frame_times"),
        )


# ----------------------------------------------------------------------
# Asset-prefix helper (matches NanoTracker's _class_asset_prefix)
# ----------------------------------------------------------------------

_PERSON_CLASS_ID = 0  # COCO class 0 = person; everything else maps to vehicle.


def asset_prefix_for_class(class_id: int) -> str:
    return "person" if class_id == _PERSON_CLASS_ID else "vehicle"
