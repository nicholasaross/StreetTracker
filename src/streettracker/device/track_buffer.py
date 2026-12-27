"""Per-track state buffer used by the live runtime.

UltralyticsTracker (see ``streettracker.inference.ultralytics_runner``)
hands us a flat ``list[Detection]`` per frame, with ``track_id`` already
populated by BotSORT. The runtime, however, needs more state than
detections carry: a rolling history of motion samples (for direction /
speed / lane), a buffered list of crops (for color voting at
finalize), a per-track HQ-best slot (the cleanest non-edge crop seen),
and snapshot bookkeeping (which ``_main_<N>.jpg`` files landed, and how
many are still on their way).

NanoTracker carried all of that on the ``Track`` objects owned by its
hand-rolled ``IoUTracker``. StreetTracker delegates tracking to
Ultralytics, so we need a thin wrapper that re-creates that state.
:class:`TrackBuffer` is that wrapper: feed it detections each frame,
and it returns the expired tracks (those that haven't been seen for
``max_misses`` consecutive frames and have no 4K snap still on its way)
so the runtime can finalize them.

Pure logic; no I/O. The single side-effecting helper is
:func:`save_thumbnail`, which writes a JPEG via OpenCV. The rest --
:func:`safe_crop`, :func:`sharpness_score`, :func:`compute_attributes`
-- are pure functions of their inputs and are unit-tested in isolation.

Ported from NanoTracker (``nano_tracker.py``):

* ``Track`` + ``CropSample`` + ``TrackPoint`` (lines 80-160)
* ``_safe_crop``, ``_sharpness_score``, ``_update_hq_best``
  (lines 317-368)
* ``IoUTracker._append_point`` (lines 266-285) -- the per-detection
  state update is what we keep; the IoU matching itself is gone because
  Ultralytics already did the work.
* ``compute_attributes`` (lines 489-530)
* ``save_thumbnail`` (lines 537-544)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from streettracker.common.coco import class_name
from streettracker.common.door_zone import DoorZone
from streettracker.common.output import format_wall
from streettracker.common.schema import (
    LEFT_TO_RIGHT,
    RIGHT_TO_LEFT,
    TrackRecord,
    asset_prefix_for_class,
)
from streettracker.common.types import Detection

if TYPE_CHECKING:
    import numpy as np


# ----------------------------------------------------------------------
# Defaults match NanoTracker (nano_tracker.py:102-106). Bumping any of
# these has cross-cutting implications -- e.g. lowering CROP_BUFFER_MAX
# reduces memory per track but may rob the color voter of large clean
# samples. Tune carefully and only via deliberate config later.

_CROP_BUFFER_MAX = 12  # halve to ~6 via [::2] on overflow
_CROP_PAD_FRAC = 0.2  # 20% bbox padding gives ALPR / OCR some context
_HQ_EDGE_MARGIN_PX = 4  # bboxes touching the frame edge are clipped
_HQ_AREA_KEEP_FRAC = 0.7  # re-score sharpness only if area >= this * current best
_HQ_SHARPNESS_TARGET_PX = 128  # downsample for sub-millisecond Laplacian

# Class-flip guardrail: a "person" track whose median bbox is wider than
# this w/h ratio is geometrically a vehicle, not a person. Measured on
# six 2026-06/07 soaks (done-bbox medians, 10,691 person / 15,254 car
# tracks): person p99 = 0.82, cyclist-paired rider max = 1.44, car
# p25 = 1.40 -- 1.5 flags the persistently-misclassified parked cars
# (all wide AND slow) with zero rider collateral in that sample. The
# per-frame class vote (PR #23) can't defend against YOLO being
# *consistently* wrong on a scene, hence this geometry cross-check.
_PERSON_ASPECT_SUSPECT = 1.5

# Persisted trajectory (``decimated_trajectory``): every 3rd frame is
# ~3 samples/s at the sub-stream's ~9 fps -- enough to interpolate a car's
# position at any instant to within a few pixels -- capped so a long dwell
# can't bloat the sidecar (~30 bytes/row).
_TRAJECTORY_STEP = 3
_TRAJECTORY_MAX_SAMPLES = 200


# ----------------------------------------------------------------------
# Per-track state.


@dataclass(slots=True)
class MotionPoint:
    """One bbox sample. Per-frame; persists for the life of the track."""

    frame_idx: int
    t: float
    cx: float
    cy: float
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


@dataclass(slots=True)
class CropSample:
    """Buffered crop used by the finalize-time color voter."""

    t: float
    score: float
    crop: np.ndarray
    on_edge: bool


@dataclass(slots=True)
class BufferedTrack:
    """Mutable per-track state -- one per active BotSORT track id.

    The runtime ingests detections into the buffer; on finalize the
    buffer hands the track back so :func:`compute_attributes` can turn
    it into a :class:`TrackRecord`.
    """

    id: int
    class_id: int
    # Confidence-weighted class vote: ``class_id -> sum(detection_score)``
    # over all detections this track has accumulated. ``class_id`` is kept
    # in sync with ``argmax(class_votes)`` after every :meth:`TrackBuffer.ingest`
    # update so fire-time and finalize-time reads of ``class_id`` agree
    # with the cumulative evidence. A single late-frame flip can no longer
    # corrupt the final class unless its detection confidence outweighs
    # the prior cumulative vote for the previous class. Empty on tracks
    # constructed manually in tests (the legacy ``class_id`` constructor
    # argument is still authoritative until the first ``ingest`` call).
    class_votes: dict[int, float] = field(default_factory=dict)
    points: list[MotionPoint] = field(default_factory=list)
    crops: list[CropSample] = field(default_factory=list)
    hq_best_crop: np.ndarray | None = None
    hq_best_score: float = 0.0
    hq_best_area: int = 0
    # 4K snaps asked for that have neither landed nor failed yet. The track
    # stays open while it has one (see :meth:`TrackBuffer.ingest`).
    snaps_in_flight: int = 0
    snap_saved_indexes: set[int] = field(default_factory=set)
    # Per-snap-index record of the asset prefix used to build the on-disk
    # path at fire time. BotSORT can reassign a track's class as evidence
    # accumulates (see ``ingest`` below), so a track may fire its first
    # snap as "person" and finalize as "vehicle" -- the on-disk filename
    # would then mismatch ``record.asset_prefix``. ``finalize_track``
    # consults this dict to rename any mismatched files.
    snap_fire_prefixes: dict[int, str] = field(default_factory=dict)
    # Per-snap-index BotSORT-tracked sub-stream bbox captured at
    # fire-decision time. ``[x1, y1, x2, y2]`` in sub-stream pixel
    # coords. Persisted into :attr:`TrackRecord.main_snap_bboxes` at
    # finalize. Analysis-side ALPR pre-cropping uses these to target
    # the exact tracked vehicle in the 4K snap instead of falling back
    # to "largest vehicle bbox", which aliases onto parked cars on the
    # far side of the road (see docs/history/anpr_tuning.md, Step 7).
    snap_fire_bboxes: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    # Per-snap-index bbox re-captured when the snap's HTTP task
    # COMPLETED (the image is exposed near response time, ~0.7-1.3 s
    # after fire -- see Step 16). Persisted into
    # :attr:`TrackRecord.main_snap_bboxes_done`; offline hint
    # resolution prefers it over the fire-time bbox when present.
    snap_done_bboxes: dict[int, tuple[int, int, int, int]] = field(default_factory=dict)
    # Per-snap-index wall-clock unix time of the fire decision and of the
    # JPEG landing on disk. Persisted into ``TrackRecord.main_snap_fire_unix``
    # / ``main_snap_done_unix`` for the exposure-timing fit (review E1.5(c)).
    snap_fire_unix: dict[int, float] = field(default_factory=dict)
    snap_done_unix: dict[int, float] = field(default_factory=dict)
    misses: int = 0  # consecutive frames the tracker did not see this id
    # ``time.monotonic()`` of the last blur-skip log line emitted for
    # this track. The runtime's snap walk throttles the per-track log
    # to once every few seconds so a fast-moving (and therefore
    # consistently blurred) vehicle doesn't flood the journal.
    last_blur_skip_logged_mono: float = 0.0

    @property
    def last_bbox(self) -> tuple[float, float, float, float] | None:
        if not self.points:
            return None
        p = self.points[-1]
        return (p.x1, p.y1, p.x2, p.y2)


# ----------------------------------------------------------------------
# Pure helpers (no module state -- safe to unit-test in isolation).


def safe_crop(
    frame: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    pad_frac: float = 0.0,
) -> np.ndarray | None:
    """Crop ``frame`` at the bbox, optionally padded by ``pad_frac`` of
    its size on each side. Clamped to frame bounds; returns ``None`` if
    the resulting region is empty.
    """
    h, w = frame.shape[:2]
    px = (x2 - x1) * pad_frac
    py = (y2 - y1) * pad_frac
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(w, int(x2 + px))
    cy2 = min(h, int(y2 + py))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return frame[cy1:cy2, cx1:cx2].copy()


def sharpness_score(crop: np.ndarray) -> float:
    """Variance-of-Laplacian sharpness score (higher = sharper).

    Downsamples to ``_HQ_SHARPNESS_TARGET_PX`` longest side so the
    Laplacian itself is sub-millisecond on a Jetson Orin even for big
    crops. Relative sharpness ranking is preserved by the downsample.
    """
    import cv2

    h, w = crop.shape[:2]
    longest = max(h, w)
    if longest > _HQ_SHARPNESS_TARGET_PX:
        scale = _HQ_SHARPNESS_TARGET_PX / float(longest)
        small = cv2.resize(
            crop,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = crop
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def save_thumbnail(crop: np.ndarray, path: Path, *, quality: int = 85) -> bool:
    """Write ``crop`` to ``path`` as a JPEG. Returns ``True`` on success.

    Failures are non-fatal at the call site -- the runtime keeps going
    and the missing tile just renders blank in the dashboard.
    """
    try:
        import cv2

        return bool(cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, quality]))
    except Exception:
        return False


def median_bbox_aspect(points: list[MotionPoint]) -> float:
    """Median w/h of the track's bboxes. Entry/exit frames contribute
    edge-clipped partials, but the median is dominated by the mid-track
    samples the threshold was measured on. 0.0 when unmeasurable."""
    ratios = sorted((p.x2 - p.x1) / (p.y2 - p.y1) for p in points if p.y2 > p.y1)
    return ratios[len(ratios) // 2] if ratios else 0.0


def decimated_trajectory(
    points: list[MotionPoint],
    *,
    step: int = _TRAJECTORY_STEP,
    max_samples: int = _TRAJECTORY_MAX_SAMPLES,
) -> list[list[float]]:
    """Every ``step``-th bbox as ``[dt, x1, y1, x2, y2]``, plus the last.

    ``dt`` is seconds since the first point (0.01 s resolution; the
    sub-stream runs ~9 fps), coords are integer sub-stream pixels. The step
    widens on long tracks so no track writes more than ``max_samples`` rows
    (~30 bytes each). Persisted to ``{session}_trajectories.jsonl`` so
    analysis can interpolate where the car was at a snap's exposure
    (review E1.5(c)).
    """
    if not points:
        return []
    stride = max(step, -(-len(points) // max_samples))  # ceil division
    picked = points[::stride]
    if picked[-1] is not points[-1]:
        picked.append(points[-1])
    t0 = points[0].t
    return [[round(p.t - t0, 2), int(p.x1), int(p.y1), int(p.x2), int(p.y2)] for p in picked]


def total_displacement(points: list[MotionPoint]) -> float:
    """Path length (sum of Euclidean step distances)."""
    if len(points) < 2:
        return 0.0
    tot = 0.0
    for i in range(1, len(points)):
        dx = points[i].cx - points[i - 1].cx
        dy = points[i].cy - points[i - 1].cy
        tot += (dx * dx + dy * dy) ** 0.5
    return tot


def update_hq_best(track: BufferedTrack, crop: np.ndarray, on_edge: bool) -> None:
    """Refresh the per-track HQ best slot. See module docstring.

    Score = area * sharpness, restricted to non-edge crops. The
    sharpness Laplacian is skipped when the area can't beat the
    current best on its own (most frames after the peak), keeping
    per-detection cost near zero on a hot pass.
    """
    if on_edge:
        return
    area = int(crop.shape[0]) * int(crop.shape[1])
    if track.hq_best_crop is not None and area < _HQ_AREA_KEEP_FRAC * track.hq_best_area:
        return
    sharp = sharpness_score(crop)
    score = area * sharp
    if track.hq_best_crop is None or score > track.hq_best_score:
        track.hq_best_crop = crop
        track.hq_best_score = score
        track.hq_best_area = area


# ----------------------------------------------------------------------
# TrackBuffer -- the runtime's view of in-flight tracks.


@dataclass(slots=True)
class TrackBuffer:
    """Per-id rolling state, fed one frame's detections at a time.

    Detections with ``track_id is None`` (BotSORT didn't promote them
    to a track) are ignored. Tracks not seen in a frame have their
    ``misses`` counter incremented; once a track's misses exceed
    ``max_misses`` it is finalized and returned from :meth:`ingest`.

    A track whose 4K snap is still on its way stays until that has landed
    or failed, so that its record lists every picture it was given. That is
    never long: a snap has its own time limit (``snapshot.timeout_s``), and
    a track that is out of sight asks for no more of them.
    """

    max_misses: int = 15
    _active: dict[int, BufferedTrack] = field(default_factory=dict)

    def active(self) -> list[BufferedTrack]:
        """Snapshot of the currently-live tracks. Live view across
        :meth:`ingest` calls; do not mutate.
        """
        return list(self._active.values())

    def ingest(
        self,
        detections: list[Detection],
        frame_idx: int,
        t: float,
        frame: np.ndarray,
    ) -> list[BufferedTrack]:
        """Update state from one frame's detections; return expired tracks.

        ``frame`` is the BGR frame that produced ``detections``; we
        sample crops from it for the color voter + HQ-best slot.

        Returns the tracks that expired on this frame -- the runtime should
        finalize them and stop referencing the returned objects (the buffer
        no longer owns them).
        """
        seen_this_frame: set[int] = set()
        h, w = frame.shape[:2]

        for d in detections:
            if d.track_id is None:
                continue
            seen_this_frame.add(d.track_id)
            tr = self._active.get(d.track_id)
            if tr is None:
                tr = BufferedTrack(id=d.track_id, class_id=d.class_id)
                self._active[d.track_id] = tr
            # Confidence-weighted class vote. ``class_id`` is always
            # ``argmax(class_votes)`` after the update; a single
            # late-frame flip can't corrupt the recorded class unless
            # its detection confidence outweighs the cumulative vote
            # for the prior class. Replaces the earlier "most-recent
            # detection wins" behaviour, which was fragile against
            # YOLO/BotSORT producing a stray bad class on the last
            # visible frame of an otherwise correctly-classified
            # track.
            tr.class_votes[d.class_id] = tr.class_votes.get(d.class_id, 0.0) + d.score
            tr.class_id = max(tr.class_votes, key=tr.class_votes.__getitem__)
            self._append_point(tr, d, frame_idx, t, frame, w, h)

        # Tick misses on tracks not seen this frame; expire those over the cap.
        expired: list[BufferedTrack] = []
        for tid in list(self._active.keys()):
            if tid in seen_this_frame:
                self._active[tid].misses = 0
            else:
                tr = self._active[tid]
                tr.misses += 1
                if tr.misses > self.max_misses and not tr.snaps_in_flight:
                    expired.append(tr)
                    del self._active[tid]
        return expired

    def flush(self) -> list[BufferedTrack]:
        """Finalize all remaining active tracks (shutdown / IR transition),
        also those with a 4K snap on its way: wait for the snaps first."""
        out = list(self._active.values())
        self._active.clear()
        return out

    @staticmethod
    def _append_point(
        tr: BufferedTrack,
        d: Detection,
        frame_idx: int,
        t: float,
        frame: np.ndarray,
        w: int,
        h: int,
    ) -> None:
        tr.points.append(
            MotionPoint(
                frame_idx=frame_idx,
                t=t,
                cx=d.cx,
                cy=d.cy,
                x1=d.x1,
                y1=d.y1,
                x2=d.x2,
                y2=d.y2,
                score=d.score,
            )
        )
        on_edge = (
            d.x1 < _HQ_EDGE_MARGIN_PX
            or d.y1 < _HQ_EDGE_MARGIN_PX
            or d.x2 > w - _HQ_EDGE_MARGIN_PX
            or d.y2 > h - _HQ_EDGE_MARGIN_PX
        )
        crop = safe_crop(frame, d.x1, d.y1, d.x2, d.y2, pad_frac=_CROP_PAD_FRAC)
        if crop is None:
            return
        tr.crops.append(CropSample(t=t, score=d.score, crop=crop, on_edge=on_edge))
        if len(tr.crops) > _CROP_BUFFER_MAX:
            # Decimate by 2 to keep the time-spread; alternative would
            # be FIFO eviction but that biases toward late-track crops
            # which often have poor lighting on departure.
            tr.crops = tr.crops[::2]
        update_hq_best(tr, crop, on_edge)


# ----------------------------------------------------------------------
# compute_attributes -- turns a finalized BufferedTrack into a TrackRecord.


def compute_attributes(
    track: BufferedTrack,
    frame_h: int,
    *,
    min_duration_s: float,
    parked_disp_px: float,
    color: str,
    t_start_wall: float,
    main_snaps: list[int] | None = None,
    frame_w: int | None = None,
    door_zone: DoorZone | None = None,
) -> TrackRecord | None:
    """Compute attributes for one finalized track; return ``None`` if filtered.

    Filters:
    * fewer than 2 motion points -- nothing to measure motion against;
    * total duration below ``min_duration_s`` -- too brief to be reliable;
    * net displacement below ``parked_disp_px`` -- track was parked
      (or BotSORT held it across a stop), not relevant for road traffic.

    ``min_duration_s`` / ``parked_disp_px`` are per-class: the caller
    resolves them via :meth:`TrackingConfig.minima_for`, since the
    car-scale defaults discard a large share of the shorter, less
    travelled person tracks.

    **Door-zone exemption.** When ``door_zone`` is given and a *person*
    track starts or ends inside it, the parked test switches from net to
    **total** displacement. A household trip that steps out of the door
    and comes straight back has near-zero net displacement by definition
    -- the very case door-origin analysis exists to count -- while a
    static false detection (a bin, a shadow on the porch) has neither net
    nor total travel, so it is still filtered. The duration floor is
    waived with it: answering the door is a seconds-long appearance.

    ``main_snaps`` is the list of N values whose ``_main_N.jpg`` actually
    landed on disk. Passed in (rather than read off the track) because
    snap writes complete asynchronously and the runtime is the source
    of truth for which fires succeeded.

    Mirrors NanoTracker's ``compute_attributes`` (nano_tracker.py:489-530)
    field-by-field, but emits a :class:`TrackRecord` dataclass instead
    of a plain dict.
    """
    if len(track.points) < 2:
        return None

    p0 = track.points[0]
    pN = track.points[-1]
    duration = pN.t - p0.t
    net_disp = ((pN.cx - p0.cx) ** 2 + (pN.cy - p0.cy) ** 2) ** 0.5
    disp = total_displacement(track.points)

    # Entry/exit position as fractional [x, y]. Computed BEFORE the
    # filters because the door-zone exemption below depends on them (and
    # they're needed by door-origin analysis either way). Needs frame
    # width to normalise x; when it's unknown (older callers) leave both
    # None so door-origin analysis skips the track rather than trusting a
    # half-scaled point.
    entry_point_frac: list[float] | None = None
    exit_point_frac: list[float] | None = None
    if frame_w and frame_h:
        entry_point_frac = [round(p0.cx / frame_w, 4), round(p0.cy / frame_h, 4)]
        exit_point_frac = [round(pN.cx / frame_w, 4), round(pN.cy / frame_h, 4)]

    at_door = (
        door_zone is not None
        and class_name(track.class_id) == "person"
        and (door_zone.contains(entry_point_frac) or door_zone.contains(exit_point_frac))
    )
    if at_door:
        if disp < parked_disp_px:
            return None
    else:
        if duration < min_duration_s:
            return None
        if net_disp < parked_disp_px:
            return None

    speed_px_s = net_disp / duration if duration > 0 else 0.0
    direction = LEFT_TO_RIGHT if pN.cx > p0.cx else RIGHT_TO_LEFT

    avg_y = sum(p.cy for p in track.points) / len(track.points)
    third = frame_h / 3.0
    lane = "top" if avg_y < third else ("middle" if avg_y < 2 * third else "bottom")

    avg_conf = sum(p.score for p in track.points) / len(track.points)
    suspect = (
        class_name(track.class_id) == "person"
        and median_bbox_aspect(track.points) >= _PERSON_ASPECT_SUSPECT
    )
    return TrackRecord(
        track_id=track.id,
        class_id=track.class_id,
        class_name=class_name(track.class_id),
        time_start=format_wall(t_start_wall + p0.t),
        time_end=format_wall(t_start_wall + pN.t),
        time_start_unix=round(t_start_wall + p0.t, 2),
        time_end_unix=round(t_start_wall + pN.t, 2),
        time_start_s=round(p0.t, 2),
        time_end_s=round(pN.t, 2),
        duration_visible=round(duration, 2),
        direction=direction,
        speed_px_s=round(speed_px_s, 1),
        color=color,
        lane=lane,
        avg_confidence=round(avg_conf, 3),
        displacement_px=round(disp, 1),
        net_displacement_px=round(net_disp, 1),
        num_detections=len(track.points),
        asset_prefix=asset_prefix_for_class(track.class_id),
        main_snaps=sorted(main_snaps) if main_snaps else [],
        # Parallel list of sub-stream bboxes captured at fire time.
        # ``None`` for any snap-index that ran before the bbox-capture
        # change landed (graceful in mixed-version sessions). The whole
        # field stays ``None`` if no snaps fired -- keeps the JSON
        # diff minimal for tracks that don't have any 4K assets.
        main_snap_bboxes=(
            [
                list(track.snap_fire_bboxes[n]) if n in track.snap_fire_bboxes else None
                for n in sorted(main_snaps)
            ]
            if main_snaps
            else None
        ),
        # Parallel list of completion-time bboxes (where the car was
        # when the 4K snap actually landed). ``None`` per element for
        # fires whose completion callback never recorded a bbox.
        main_snap_bboxes_done=(
            [
                list(track.snap_done_bboxes[n]) if n in track.snap_done_bboxes else None
                for n in sorted(main_snaps)
            ]
            if main_snaps
            else None
        ),
        # Parallel snap timing: fire decision and JPEG-on-disk, wall clock.
        main_snap_fire_unix=(
            [
                round(track.snap_fire_unix[n], 3) if n in track.snap_fire_unix else None
                for n in sorted(main_snaps)
            ]
            if main_snaps
            else None
        ),
        main_snap_done_unix=(
            [
                round(track.snap_done_unix[n], 3) if n in track.snap_done_unix else None
                for n in sorted(main_snaps)
            ]
            if main_snaps
            else None
        ),
        class_suspect=suspect,
        entry_point_frac=entry_point_frac,
        exit_point_frac=exit_point_frac,
    )
