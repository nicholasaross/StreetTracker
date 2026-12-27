"""Async live-runtime loop for the Orin deployment.

This module is the integrator: it wires together the building blocks
landed in PR 3a-3d (config, snapshotter, IR detector, dashboard) plus
the in-tree pieces (inference, sources, snap planner, track buffer,
output writers) into one cohesive asyncio loop.

Design (locked in via CLAUDE.md before code was written):

* **Asyncio throughout.** ``asyncio.run(run_session(...))`` is the
  entry point. The blocking ``cv2.VideoCapture.read()`` source lives
  on a background thread that pushes frames into an ``asyncio.Queue``;
  blocking inference runs via ``loop.run_in_executor``. HTTP -- both
  the Reolink snapshotter and the dashboard -- is ``aiohttp``.
* **A file waits, a camera doesn't.** The reader of a video file waits for
  the tracker, so every frame is processed. A live camera's newest frame
  replaces the one still waiting (:func:`_frame_sender`).
* **Frozen config.** :class:`~streettracker.common.config.StreetTrackerConfig`
  is the single source of truth for tunables. Nothing in this module
  reads JSON; nothing here mutates the config.
* **Graceful shutdown.** ``SIGTERM`` / ``SIGINT`` flip an
  ``asyncio.Event``; the consumer notices, stops pulling frames,
  drains in-flight tracks through finalize, writes a final summary
  HTML + ``data.json`` + ``meta.json`` + ``hourly.json``, stops the
  dashboard, and exits 0. The drain phase is bounded by
  ``shutdown_grace_s`` (default 30s) so systemd's ``TimeoutStopSec``
  doesn't ``SIGKILL`` us mid-write.
* **RTSP reconnect** is the producer thread's job, not the consumer's
  -- on source exhaustion (file source: end-of-file; RTSP: connection
  drop) the producer either exits cleanly (file) or reopens with
  exponential backoff (RTSP). The consumer sees a continuous frame
  stream either way.
* **Heavy unit tests + manual Orin smoke.** The on-device end-to-end
  path (Ultralytics .engine + Reolink RTSP) cannot run in CI. Per-frame
  logic and shutdown ordering are testable here; the live frame loop
  is exercised by sshing into the Orin against the real camera.

Replaces the synchronous main loop in NanoTracker
(``nano_tracker.py:1250-1673``); behaviour is otherwise preserved so
existing session output remains schema-compatible.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import aiohttp

from streettracker.common.coco import class_name
from streettracker.common.color import vote_color
from streettracker.common.config import StreetTrackerConfig
from streettracker.common.door_zone import DoorZone
from streettracker.common.fileio import atomic_write_json
from streettracker.common.hourly import build_hourly_rollup
from streettracker.common.output import EventLog, IREventLog, format_wall, save_json
from streettracker.common.schema import (
    DeviceClocks,
    IRPeriod,
    SessionMeta,
    TrackRecord,
    asset_prefix_for_class,
)
from streettracker.common.session_files import SessionFiles
from streettracker.common.summary import (
    SummaryRows,
    SummarySnapshot,
    render_summary,
    write_summary,
)
from streettracker.device.dashboard import Dashboard, start_dashboard
from streettracker.device.frame_times import FrameTimes
from streettracker.device.ir_detector import IRDetector
from streettracker.device.jetson import read_clocks
from streettracker.device.snap_planner import (
    RoadGateConfig,
    SnapPlanner,
    SnapPlannerConfig,
    TriggerDirection,
)
from streettracker.device.snapshotter import (
    ReolinkSnapshotter,
    build_snap_url,
    run_cleanup_task,
)
from streettracker.device.track_buffer import (
    BufferedTrack,
    TrackBuffer,
    compute_attributes,
    decimated_trajectory,
    save_thumbnail,
    sharpness_score,
)

if TYPE_CHECKING:
    import numpy as np

    from streettracker.common.types import Detection
    from streettracker.sources.base import FrameSource

logger = logging.getLogger(__name__)


# How many frames may wait between the reader's thread and the tracker. A
# video file's reader stays two frames ahead, so decoding never holds the
# tracker up. From a live camera only the newest frame is worth keeping: once
# the tracker falls behind, every frame it takes has waited in this queue, and
# with two places that was about 150 ms instead of 50.
_FILE_QUEUE_SIZE = 2
_LIVE_QUEUE_SIZE = 1

# Frame buffer sentinel: producer pushes None when it has nothing more
# to yield (file source EOF, or shutdown_event tripped mid-frame).
_END_OF_FRAMES = None

# 20% bbox padding for the center-sharpness probe used by the snap
# planner's blur gate. Matches NanoTracker.
_BLUR_GATE_INSET_FRAC = 0.2

# Rendering the summary page happens on the event loop and should take a few
# milliseconds. One frame is ~110 ms at the sub-stream's 9 fps; warn if a
# render ever costs that much, because then frames are being held up again.
_SLOW_SUMMARY_RENDER_MS = 100.0


@dataclass(slots=True)
class QueuedFrame:
    """A frame on its way from the reader's thread to the tracker.

    Created as the frame comes off the source, which is what the two ``read``
    times record. The frame may then wait while the tracker is busy.
    """

    idx: int
    source_t: float  # the source's own time; a video file's timeline
    image: np.ndarray
    read_unix: float = field(default_factory=time.time)  # a live session's timeline
    read_perf: float = field(default_factory=time.perf_counter)  # to measure the wait


# ----------------------------------------------------------------------
# Session context -- the mutable backbone of one run.


@dataclass(slots=True)
class SessionContext:
    """Mutable state shared across one session.

    Created by :func:`run_session`, passed by reference to per-frame
    helpers. The fields here are roughly what NanoTracker held as
    closure-captured locals in ``main()`` (nano_tracker.py:1269-1292);
    making them an explicit object keeps the per-frame logic testable
    without spinning up the whole loop.
    """

    config: StreetTrackerConfig
    output_dir: Path
    session_label: str
    t_start_wall: float
    t_start_mono: float

    # Pluggable subsystems. Several are Optional so tests can stub them
    # (e.g. inference is None when the test exercises only the
    # ingest -> finalize -> summary path).
    yolo: Any  # UltralyticsTracker or test stub with .track(frame) -> list[Detection]
    ir: IRDetector
    buffer: TrackBuffer
    event_log: EventLog
    is_file_source: bool

    snapshotter: ReolinkSnapshotter | None = None
    dashboard: Dashboard | None = None
    planner: SnapPlanner | None = None  # lazy on first frame (needs frame w/h)
    # IR events sidecar log -- crash-safe transition record so a SIGKILL
    # mid-IR-period doesn't lose the start timestamp. Optional so tests
    # that build a SessionContext directly can leave it ``None``; the
    # process_frame code path guards on it.
    ir_events_log: IREventLog | None = None
    # Per-track decimated bbox trajectory sidecar
    # (``{session}_trajectories.jsonl``, one fsynced line per kept track).
    # Kept out of TrackRecord so data.json -- read by every analysis tool
    # -- doesn't grow. Optional so directly-built test contexts can skip it.
    trajectory_log: EventLog | None = None

    # Operator-traced door zone (configs/door_zone.json), loaded once at
    # session start. ``None`` when the install has no door zone -- then
    # finalize behaves exactly as it did before the zone existed. Read by
    # convention rather than through camera.json deliberately: it keeps
    # the strict-loader schema unchanged, so deploying this needs no
    # config edit and can't crash-loop the service.
    door_zone: DoorZone | None = None

    # The Jetson's clock limits when the session started, for the metadata.
    device_clocks: DeviceClocks | None = None

    # Output accumulators -- written to disk at session end.
    records: list[TrackRecord] = field(default_factory=list)
    ir_periods: list[IRPeriod] = field(default_factory=list)
    # The summary page's rows: one per kept record, serialised once when the
    # track is finalised, so regenerating the page never walks ``records``.
    summary_rows: SummaryRows = field(default_factory=SummaryRows)
    # The background write of the summary page started by the last idle
    # regeneration, if any (see start_html_write).
    html_write_task: asyncio.Future[None] | None = None

    # Counters / housekeeping.
    frames_processed: int = 0
    frames_inferred: int = 0
    frames_dropped: int = 0  # replaced by a newer one before the tracker was free (live only)
    frame_times: FrameTimes = field(default_factory=FrameTimes)
    raw_track_count: int = 0  # pre min-duration filter, for parity with NanoTracker
    html_dirty: bool = False
    html_writes: int = 0
    last_finalize_mono: float = 0.0
    last_html_write_mono: float = 0.0
    frame_w: int = 0
    frame_h: int = 0
    # Cumulative count of frames where the snap planner returned
    # ``reason="blur_gate"`` (sharpness below ``min_sharpness``). Frames
    # are counted, not tracks -- a fast vehicle can contribute many
    # blur-skipped frames over its visible span. Surfaced in
    # SessionMeta.snap_stats at session end so post-cutover ANPR tuning
    # can correlate this against capture coverage.
    blur_skip_count: int = 0
    # Pipeline (continuous in-band) accounting. ``pipeline_fires_total``
    # is the aggregate of successful pipeline submits across all tracks.
    # ``pipeline_throttled`` counts frames where the per-track interval
    # blocked a fire; ``pipeline_budget_exhausted`` counts frames where
    # the per-track pipeline cap blocked a fire. Together they give the
    # operator visibility into whether the configured interval / cap is
    # too tight, too loose, or just right.
    pipeline_fires_total: int = 0
    pipeline_throttled: int = 0
    pipeline_budget_exhausted: int = 0
    # Door-zone 4K fires (see SnapPlanner.consider_door). Counted apart
    # from the pipeline so the operator can see door coverage arriving
    # without it being masked by road traffic volume.
    door_fires_total: int = 0
    # Per-track pipeline stats captured at finalize-time (so each entry
    # corresponds to a single track's complete visible history). At
    # session end we render p50/p90/max distributions into snap_stats.
    per_track_fires_total: list[int] = field(default_factory=list)
    per_track_time_in_band_ms: list[float] = field(default_factory=list)

    @property
    def session_t(self) -> float:
        """Seconds since session start. Use only for housekeeping --
        per-frame ``session_t`` is computed from the source's own ``t``
        (file) or the time it was read (live), see :func:`_compute_session_t`."""
        return time.monotonic() - self.t_start_mono


# ----------------------------------------------------------------------
# Pure helpers.


def make_session_label(prefix: str, t_start_wall: float) -> str:
    """``{prefix}_YYYYMMDD_HHMMSS`` local-time label.

    Matches NanoTracker's session label format so the output directory
    naming convention stays stable.
    """
    import datetime

    stamp = datetime.datetime.fromtimestamp(t_start_wall).astimezone().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def session_paths(output_root: Path, session_label: str) -> dict[str, Path]:
    """The file paths the runtime writes during / after a session."""
    files = SessionFiles(output_root / session_label)
    return {
        "dir": files.session_dir,
        "events_jsonl": files.events,
        "ir_events_jsonl": files.ir_events,
        "trajectories_jsonl": files.trajectories,
        "data_json": files.data,
        "meta_json": files.meta,
        "hourly_json": files.hourly,
        "summary_html": files.summary_html,
        "heartbeat": files.session_dir / ".heartbeat",
    }


def _percentile_summary(
    xs: list[float], *, ms_unit: bool = False, round_ndigits: int = 1
) -> dict[str, float | int]:
    """Nearest-rank percentile summary used in snap_stats distributions.

    Same convention as ``ReolinkSnapshotter.latency_summary`` -- no
    interpolation, rounded to ``round_ndigits``. ``ms_unit=True`` emits
    ``p50_ms`` style keys for time-unit histograms; otherwise plain
    ``p50``.
    """
    sorted_xs = sorted(xs)
    n = len(sorted_xs)

    def pct(p: float) -> float:
        return sorted_xs[min(n - 1, int(n * p))]

    sfx = "_ms" if ms_unit else ""
    return {
        "n": n,
        f"p50{sfx}": round(pct(0.5), round_ndigits),
        f"p90{sfx}": round(pct(0.9), round_ndigits),
        f"max{sfx}": round(sorted_xs[-1], round_ndigits),
        f"mean{sfx}": round(sum(sorted_xs) / n, round_ndigits),
    }


def build_session_meta(ctx: SessionContext) -> SessionMeta:
    """Snapshot of session metadata, written at session end."""
    elapsed = ctx.session_t
    frame_times = ctx.frame_times.summary()
    snap_stats: dict[str, Any] | None = None
    if ctx.snapshotter is not None:
        s = ctx.snapshotter.stats
        snap_stats = {
            "attempts": s.attempts,
            "successes": s.successes,
            "failures": s.failures,
            "dropped": s.dropped,
            "blur_skipped_frames": ctx.blur_skip_count,
            # Pipeline-mode accounting. Aggregated from the planner's
            # per-frame decisions, not the snapshotter (which only sees
            # the union of fire submits). Present even when pipelining
            # is disabled -- the values are just zero, which makes
            # before/after comparisons in soak _meta.json files easier.
            "pipeline_fires": ctx.pipeline_fires_total,
            "pipeline_throttled": ctx.pipeline_throttled,
            "pipeline_budget_exhausted": ctx.pipeline_budget_exhausted,
            "latency": s.latency_summary(),
        }
        # Per-track distributions: only emitted when we actually have
        # finalized tracks with pipeline state. Lets us tune
        # pipeline_interval_ms after a soak by reading the achieved
        # fires-per-track distribution against time-in-band.
        if ctx.per_track_fires_total:
            snap_stats["fires_per_track"] = {
                **_percentile_summary(
                    [float(x) for x in ctx.per_track_fires_total],
                    round_ndigits=2,
                ),
                "zero": sum(1 for x in ctx.per_track_fires_total if x == 0),
            }
        if ctx.per_track_time_in_band_ms:
            snap_stats["time_in_band_ms_per_track"] = _percentile_summary(
                ctx.per_track_time_in_band_ms, ms_unit=True
            )
    return SessionMeta(
        session_label=ctx.session_label,
        session_start_unix=ctx.t_start_wall,
        frames_processed=ctx.frames_processed,
        pipe_fps=round(ctx.frames_processed / elapsed, 2) if elapsed > 0 else 0.0,
        avg_infer_ms=frame_times["infer"]["mean_ms"] if frame_times else 0.0,
        ir_periods=list(ctx.ir_periods),
        snap_stats=snap_stats,
        # Sub-stream frame size captured from the first frame -- used by
        # analysis-side ALPR to scale per-snap bboxes (which live in
        # sub-stream coords on the TrackRecord) into the 4K snap's coord
        # system. ``[0, 0]`` only if the session never saw a frame.
        frame_size=[ctx.frame_w, ctx.frame_h] if ctx.frame_w and ctx.frame_h else None,
        frames_dropped=ctx.frames_dropped,
        device_clocks=ctx.device_clocks,
        frame_times=frame_times,
    )


def _compute_session_t(ctx: SessionContext, frame: QueuedFrame) -> float:
    """Per-frame session time.

    For file sources, video-time (``frame_idx / fps``) makes durations
    meaningful even when inference runs faster or slower than realtime.
    For live RTSP, wall-clock seconds since session start keeps a
    single contiguous timeline across reconnects. It is the time the frame
    was read, not the time the tracker got to it: how long a frame waits
    varies, and that would distort the track's path over time.
    """
    return frame.source_t if ctx.is_file_source else frame.read_unix - ctx.t_start_wall


def _maybe_lazy_init_planner(ctx: SessionContext) -> None:
    """Build the SnapPlanner once the first frame has given us w/h.

    Pulled out so tests can preload ``ctx.planner`` directly without
    needing a real frame.
    """
    if ctx.planner is not None or ctx.snapshotter is None:
        return
    if ctx.frame_w <= 0 or ctx.frame_h <= 0:
        return
    cfg = ctx.config.snapshot
    road_gate: RoadGateConfig | None = None
    if cfg.snap_gate is not None:
        s = cfg.snap_gate
        directions: list[TriggerDirection] | None = None
        if s.trigger_directions is not None:
            directions = list(s.trigger_directions)  # type: ignore[arg-type]
        road_gate = RoadGateConfig(
            polygon_frac=list(s.polygon_frac),
            trigger_t_prime=list(s.trigger_t_prime),
            t_usable_frac=s.t_usable_frac,
            trigger_directions=directions,
            pipeline_interval_ms=s.pipeline_interval_ms,
            pipeline_max_per_track=s.pipeline_max_per_track,
            pipeline_interval_ms_by_direction=(
                dict(s.pipeline_interval_ms_by_direction)
                if s.pipeline_interval_ms_by_direction is not None
                else None
            ),
            # The strict loader passes dict values through untyped (JSON
            # lists); RoadGate.from_config validates keys + ranges.
            pipeline_t_usable_by_direction=(
                {k: (v[0], v[1]) for k, v in s.pipeline_t_usable_by_direction.items()}
                if s.pipeline_t_usable_by_direction is not None
                else None
            ),
        )
    ctx.planner = SnapPlanner(
        frame_width=ctx.frame_w,
        frame_height=ctx.frame_h,
        config=SnapPlannerConfig(
            area_threshold_frac=cfg.area_threshold_frac,
            min_sharpness=cfg.min_sharpness,
            post_fire_cooldown_frames=cfg.post_fire_cooldown_frames,
            road_gate=road_gate,
        ),
        door_zone=ctx.door_zone,
    )
    logger.info(
        "[runtime] SnapPlanner initialized (%dx%d, mode=%s, door_snaps=%s)",
        ctx.frame_w,
        ctx.frame_h,
        "road_gate" if road_gate is not None else "none",
        "on" if ctx.door_zone is not None else "off",
    )
    if road_gate is None:
        logger.warning(
            "[runtime] the config has no snapshot.snap_gate: no 4K snap of a passing vehicle"
            " will be taken"
        )


def _bbox_center_sharpness(
    frame: np.ndarray, bbox: tuple[float, float, float, float]
) -> float | None:
    """Sharpness of the bbox's center 60% region (matches NanoTracker)."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bx1 = max(0, int(x1))
    by1 = max(0, int(y1))
    bx2 = min(fw, int(x2))
    by2 = min(fh, int(y2))
    bw = bx2 - bx1
    bh = by2 - by1
    if bw <= 0 or bh <= 0:
        return None
    mx = int(bw * _BLUR_GATE_INSET_FRAC)
    my = int(bh * _BLUR_GATE_INSET_FRAC)
    cx1 = bx1 + mx
    cx2 = bx2 - mx
    cy1 = by1 + my
    cy2 = by2 - my
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return sharpness_score(frame[cy1:cy2, cx1:cx2])


def _main_snap_path(output_dir: Path, prefix: str, track_id: int, snap_index: int) -> Path:
    """``{output_dir}/{prefix}_{id}_main_{N}.jpg`` path for a fire."""
    return output_dir / f"{prefix}_{track_id}_main_{snap_index}.jpg"


def _rename_snap_file(
    output_dir: Path,
    track_id: int,
    snap_index: int,
    old_prefix: str,
    new_prefix: str,
) -> bool:
    """Rename a saved ``_main_N.jpg`` from ``old_prefix`` to ``new_prefix``.

    Called when a track's class flips between fire and finalize (BotSORT
    can reassign a track's class as evidence accumulates). Best-effort:
    a missing source file or an existing destination is logged and
    swallowed -- the alternative is a crashing finalize for a cosmetic
    issue.
    """
    old = _main_snap_path(output_dir, old_prefix, track_id, snap_index)
    new = _main_snap_path(output_dir, new_prefix, track_id, snap_index)
    try:
        if not old.exists():
            return False
        if new.exists():
            logger.warning(
                "[snap] cannot rename %s -> %s: destination exists",
                old.name,
                new.name,
            )
            return False
        old.rename(new)
        logger.info("[snap] renamed %s -> %s (class-flip)", old.name, new.name)
        return True
    except OSError as exc:
        logger.warning("[snap] rename failed %s -> %s: %s", old.name, new.name, exc)
        return False


def _fire_snap(ctx: SessionContext, track: BufferedTrack, snap_index: int) -> None:
    """Submit a snapshotter fire and mark the index on the track."""
    if ctx.snapshotter is None:
        return
    fire_prefix = asset_prefix_for_class(track.class_id)
    out_path = _main_snap_path(ctx.output_dir, fire_prefix, track.id, snap_index)
    task = ctx.snapshotter.submit(out_path)
    if task is None:
        return  # snapshotter dropped (concurrency cap)
    track.snaps_in_flight += 1
    track.snap_fire_prefixes[snap_index] = fire_prefix
    track.snap_fire_unix[snap_index] = time.time()
    # Capture the BotSORT-tracked sub-stream bbox at the moment of
    # fire so analysis-side ALPR can pre-crop the 4K snap to the
    # tracked vehicle (vs largest-in-frame). Stored as integer pixel
    # coords; ``last_bbox`` is None only for brand-new tracks with
    # zero motion points, which can't fire a snap, so the guard is
    # defensive.
    last_bbox = track.last_bbox
    if last_bbox is not None:
        track.snap_fire_bboxes[snap_index] = (
            int(last_bbox[0]),
            int(last_bbox[1]),
            int(last_bbox[2]),
            int(last_bbox[3]),
        )

    def _on_done(t: asyncio.Task[bool]) -> None:
        track.snaps_in_flight -= 1  # landed or not, the track needn't wait for it
        with contextlib.suppress(Exception):
            if not t.result():
                return
            track.snap_done_unix[snap_index] = time.time()
            track.snap_saved_indexes.add(snap_index)
            # Re-capture the track's bbox at snap COMPLETION. The 4K
            # HTTP snap lands ~0.7-1.3s after the fire decision (p50
            # 710 ms) and the image is exposed near response time, so
            # the completion-time bbox is where the car actually IS in
            # the saved image -- the Step 16 triage showed 96 % of R→L
            # read failures were the car exiting its fire-time bbox in
            # that gap. Offline hint resolution prefers this when
            # present. If the track went out of sight before the snap
            # landed, ``last_bbox`` is its final observed position --
            # still closer to the truth than the fire-time box.
            done_bbox = track.last_bbox
            if done_bbox is not None:
                track.snap_done_bboxes[snap_index] = (
                    int(done_bbox[0]),
                    int(done_bbox[1]),
                    int(done_bbox[2]),
                    int(done_bbox[3]),
                )

    task.add_done_callback(_on_done)


def _settle_planner(ctx: SessionContext, track: BufferedTrack) -> None:
    """Take the track's snap counts for the session's distributions, then let
    the planner forget it. The counts mean something only with a road gate:
    without one there is no band for a track to spend time in."""
    if ctx.planner is None or ctx.snapshotter is None:
        return
    if ctx.planner.road_gate is not None:
        stats = ctx.planner.track_pipeline_stats(track.id)
        if stats is not None:
            ctx.per_track_fires_total.append(int(stats["fires_total"]))
            ctx.per_track_time_in_band_ms.append(float(stats["time_in_band_ms"]))
    ctx.planner.forget(track.id)


def _settle_snap_names(ctx: SessionContext, track: BufferedTrack, final_prefix: str) -> None:
    """Rename the saved 4K snaps whose fire-time prefix differs from the
    final class. BotSORT can flip a track's class mid-life (person <->
    vehicle), so a track may have fired its first snaps under one prefix and
    finalize under the other. Without this rename the on-disk filenames
    disagree with ``record.asset_prefix`` and downstream consumers (summary
    HTML, ALPR runner) treat the files as orphans."""
    for snap_index in sorted(track.snap_saved_indexes):
        fire_prefix = track.snap_fire_prefixes.get(snap_index)
        if fire_prefix is not None and fire_prefix != final_prefix:
            _rename_snap_file(ctx.output_dir, track.id, snap_index, fire_prefix, final_prefix)


def _vote_track_color(track: BufferedTrack) -> str:
    """The color of the largest non-edge crop -- biggest sample beats
    sharpest when color is uniform across the vehicle."""
    if not track.crops:
        return "unknown"
    non_edge = [c for c in track.crops if not c.on_edge] or track.crops
    best = max(non_edge, key=lambda c: int(c.crop.shape[0]) * int(c.crop.shape[1]))
    return vote_color(best.crop)


def _save_tiles(ctx: SessionContext, track: BufferedTrack, prefix: str) -> None:
    """The dashboard's tile, from the middle of the pass, and the HQ best."""
    if not (ctx.config.output.save_thumbnails and track.crops):
        return
    midpoint_t = 0.5 * (track.points[0].t + track.points[-1].t)
    mid_crop = min(track.crops, key=lambda c: abs(c.t - midpoint_t)).crop
    save_thumbnail(mid_crop, ctx.output_dir / f"{prefix}_{track.id}.jpg")
    if track.hq_best_crop is not None:
        save_thumbnail(
            track.hq_best_crop, ctx.output_dir / f"{prefix}_{track.id}_hq.jpg", quality=95
        )


def finalize_track(ctx: SessionContext, track: BufferedTrack) -> None:
    """Convert a buffered track to a :class:`TrackRecord` and persist.

    Call it only once the track's 4K snaps have landed or failed: one that
    lands later is on disk but in no record, so nothing downstream knows
    where its vehicle was. The buffer keeps a track until then
    (:meth:`TrackBuffer.ingest`); before a :meth:`TrackBuffer.flush`, wait
    for the snapshotter.

    Steps:
      1. Collect the track's snap counts and let the planner forget it.
      2. Settle the asset prefix, and rename the 4K snaps saved under another.
      3. Color vote over buffered crops (non-edge first).
      4. Save thumbnails (dashboard tile + HQ best).
      5. Build TrackRecord; if filtered (too short / parked), drop.
      6. Append to EventLog + in-memory record list; mark HTML dirty.
    """
    ctx.raw_track_count += 1
    _settle_planner(ctx, track)
    prefix = asset_prefix_for_class(track.class_id)
    _settle_snap_names(ctx, track, prefix)
    color = _vote_track_color(track)
    _save_tiles(ctx, track, prefix)

    # The minima are per-class -- the car-scale defaults discard a large
    # share of person tracks -- and door-touching walks are exempted from
    # the parked test, since stepping out and back has no net displacement.
    min_duration_s, parked_disp_px = ctx.config.tracking.minima_for(
        track.class_id, class_name(track.class_id)
    )
    record = compute_attributes(
        track,
        frame_h=ctx.frame_h or 1080,
        min_duration_s=min_duration_s,
        parked_disp_px=parked_disp_px,
        color=color,
        t_start_wall=ctx.t_start_wall,
        main_snaps=sorted(track.snap_saved_indexes),
        frame_w=ctx.frame_w or None,
        door_zone=ctx.door_zone,
    )
    if record is None:
        return

    ctx.event_log.append(record)
    if ctx.trajectory_log is not None:
        ctx.trajectory_log.append(
            {
                "track_id": record.track_id,
                "t0_unix": round(ctx.t_start_wall + track.points[0].t, 3),
                "points": decimated_trajectory(track.points),
            }
        )
    ctx.records.append(record)
    ctx.summary_rows.add(record)
    ctx.last_finalize_mono = time.monotonic()
    ctx.html_dirty = True


def _summary_snapshot(ctx: SessionContext) -> SummarySnapshot:
    """Render the summary page from the rows accumulated at finalise.

    Cheap whatever the session's length: the rows are already serialised.
    Marks the page clean, since the snapshot holds every record so far.
    """
    if len(ctx.summary_rows) != len(ctx.records):
        # ``records`` was changed other than through finalize_track (tests
        # build contexts that way). Rebuild the rows once to match.
        ctx.summary_rows = SummaryRows(ctx.records)
    snapshot = render_summary(
        ctx.summary_rows,
        ctx.session_label,
        build_session_meta(ctx).to_json_dict(),
        refresh_seconds=ctx.config.output.html_refresh_seconds,
    )
    ctx.html_dirty = False
    return snapshot


def _summary_html_path(ctx: SessionContext) -> Path:
    return SessionFiles(ctx.output_dir).summary_html


def write_html(ctx: SessionContext) -> None:
    """Regenerate the session's summary HTML + ``vehicles.json`` row payload,
    and wait for the files to be written. Used at session end; the per-frame
    path is :func:`start_html_write`."""
    write_summary(_summary_snapshot(ctx), ctx.output_dir, _summary_html_path(ctx))
    ctx.html_writes += 1
    ctx.last_html_write_mono = time.monotonic()


def start_html_write(ctx: SessionContext) -> bool:
    """Regenerate the summary page without holding up frame processing.

    The page is rendered here, on the event loop, which takes milliseconds
    now that rows are kept ready (:class:`SummaryRows`); the file writes go to
    a worker thread. Returns ``False`` and leaves the page marked dirty if the
    previous write is still in flight, so the caller's idle check comes round
    again on a later frame.

    Until 2026-11 the whole regeneration ran inline in ``process_frame``. It
    cost 0.5 s plus 0.24 ms per record held, during which no frame was
    processed: 5.5 % of kept tracks were cut short at a regeneration
    (``.claude/loop_stall_check.py``).
    """
    task = ctx.html_write_task
    if task is not None and not task.done():
        return False
    started = time.monotonic()
    snapshot = _summary_snapshot(ctx)
    held_ms = (time.monotonic() - started) * 1000.0
    if held_ms > _SLOW_SUMMARY_RENDER_MS:
        logger.warning(
            "[runtime] rendering the summary page held the loop for %.0f ms (%d rows)",
            held_ms,
            len(ctx.summary_rows),
        )

    def _done(t: asyncio.Future[None]) -> None:
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            # Not fatal, and not retried until the next kept track marks the
            # page dirty again: a disk that can't take the write would
            # otherwise be retried on every frame.
            logger.warning("[runtime] summary page write failed: %s", exc)
            return
        ctx.html_writes += 1
        ctx.last_html_write_mono = time.monotonic()

    task = asyncio.get_running_loop().run_in_executor(
        None, write_summary, snapshot, ctx.output_dir, _summary_html_path(ctx)
    )
    task.add_done_callback(_done)
    ctx.html_write_task = task
    return True


async def settle_html_write(ctx: SessionContext, *, timeout_s: float = 10.0) -> None:
    """Wait for an in-flight background page write, so the final write at
    session end can't be overwritten by an older one finishing late."""
    task = ctx.html_write_task
    if task is not None and not task.done():
        await asyncio.wait([task], timeout=timeout_s)


def write_session_outputs(ctx: SessionContext, *, no_html: bool, no_json: bool) -> None:
    """Write the consolidated final outputs at session end.

    Idempotent: callable from a ``finally:`` block even if the loop
    body never completed a full frame -- empty lists serialize cleanly.

    Each JSON file is replaced in one step and ``_data.json`` is written
    last, so a session that has a ``_data.json`` has all three files whole.
    A shutdown killed part-way (systemd's ``TimeoutStopSec``) leaves no
    ``_data.json``, which is the sign ``pull`` looks for before rebuilding
    the set from the events log (``common/recover.py``).
    """
    paths = session_paths(ctx.output_dir.parent, ctx.session_label)
    if not no_html:
        write_html(ctx)
    if not no_json:
        records_widened = cast("list[TrackRecord | dict[str, Any]]", list(ctx.records))
        ir_widened = cast("list[IRPeriod | dict[str, Any]]", list(ctx.ir_periods))
        atomic_write_json(paths["hourly_json"], build_hourly_rollup(records_widened, ir_widened))
        save_json(
            records_widened,
            build_session_meta(ctx),
            paths["data_json"],
            paths["meta_json"],
        )


# ----------------------------------------------------------------------
# Per-frame body.


async def _update_ir(ctx: SessionContext, frame: np.ndarray) -> bool:
    """Feed the frame to the IR detector and handle a day/night transition.

    Returns ``True`` while the camera is in IR mode, when the frame must not
    be inferred. The same wall time goes to the detector and to the sidecar
    IREventLog, so the transition timestamps round-trip exactly even if a
    SIGKILL lands right after one is recorded.
    """
    wall_time = time.time()
    was_in_ir = ctx.ir.in_ir_mode
    closed = ctx.ir.update(frame, wall_time)
    if closed is not None:
        ctx.ir_periods.append(closed)
        if ctx.ir_events_log is not None:
            ctx.ir_events_log.append_end(wall_time)
        logger.info("[runtime] returning to day at %s -- resuming inference", closed.end)
    if not was_in_ir and ctx.ir.in_ir_mode:
        if ctx.ir_events_log is not None:
            ctx.ir_events_log.append_start(wall_time)
        logger.info(
            "[runtime] entering IR/night at %s -- skipping inference",
            format_wall(wall_time),
        )
        # Cut active tracks cleanly across the day/night boundary, once their
        # last 4K snaps have landed. No frame is inferred in IR mode, so the
        # wait costs nothing.
        if ctx.snapshotter is not None:
            await ctx.snapshotter.drain()
        for tr in ctx.buffer.flush():
            finalize_track(ctx, tr)
    return ctx.ir.in_ir_mode


@dataclass(slots=True, frozen=True)
class _TrackProbe:
    """One track's box on this frame, and the sharpness of the frame inside
    it (``None`` when the blur gate is off or the box is empty).

    Measured once per frame and shared by the trigger, pipeline and door
    decisions, which all look at the same box on the same frame.
    """

    track: BufferedTrack
    bbox: tuple[float, float, float, float]
    sharpness: float | None


def _probe_visible_tracks(ctx: SessionContext, frame: np.ndarray) -> list[_TrackProbe]:
    """Box and sharpness for every track seen on this frame.

    A track the detector has lost stays open for ``tracking.max_misses``
    frames, but its last box says nothing about where it is now. Until
    2026-12-27 it went on asking for 4K snaps in that time, as if it were
    still there. Of the pictures of cars asked for after the last sighting,
    0.5 % gave a usable plate, against 8.4 % of the others, and where that
    could be checked it was mostly another car's.
    """
    measure = ctx.config.snapshot.min_sharpness > 0.0
    probes: list[_TrackProbe] = []
    for tr in ctx.buffer.active():
        if tr.misses or not tr.points:
            continue
        p = tr.points[-1]
        bbox = (p.x1, p.y1, p.x2, p.y2)
        probes.append(
            _TrackProbe(tr, bbox, _bbox_center_sharpness(frame, bbox) if measure else None)
        )
    return probes


def _fire_triggers(
    ctx: SessionContext, planner: SnapPlanner, probes: list[_TrackProbe], frame_idx: int
) -> None:
    """Trigger decisions: at most one fire per trigger per track."""
    min_sharpness = ctx.config.snapshot.min_sharpness
    for probe in probes:
        tr = probe.track
        decision = planner.consider(
            track_id=tr.id,
            bbox=probe.bbox,
            frame_idx=frame_idx,
            sharpness=probe.sharpness,
        )
        if not decision.should_fire or decision.snap_index is None:
            # Surface blur-gate rejections with per-track throttle so
            # the journal carries enough signal to correlate against
            # capture coverage without flooding on a fast vehicle
            # (which can stay blurred for its whole visible span).
            # Mirrors NanoTracker (nano_tracker.py:1514-1519); my PR
            # 3e port silently dropped these.
            if decision.reason == "blur_gate":
                ctx.blur_skip_count += 1
                now_mono = time.monotonic()
                if now_mono - tr.last_blur_skip_logged_mono >= 5.0:
                    logger.info(
                        "[snap] track %d blur skip (sharpness=%.0f < min=%.0f)",
                        tr.id,
                        probe.sharpness if probe.sharpness is not None else 0.0,
                        min_sharpness,
                    )
                    tr.last_blur_skip_logged_mono = now_mono
            continue
        logger.info(
            "[snap] track %d fire %d reason=%s score=%.3f",
            tr.id,
            decision.snap_index,
            decision.reason,
            decision.score,
        )
        _fire_snap(ctx, tr, decision.snap_index)


def _fire_pipeline(
    ctx: SessionContext,
    planner: SnapPlanner,
    probes: list[_TrackProbe],
    frame_idx: int,
    wall_ms: float,
) -> None:
    """Pipeline (continuous in-band) decisions. A disabled pipeline
    (interval 0) costs almost nothing: ``consider_pipeline`` returns on its
    interval check."""
    for probe in probes:
        tr = probe.track
        decision = planner.consider_pipeline(
            track_id=tr.id,
            bbox=probe.bbox,
            frame_idx=frame_idx,
            wall_ms=wall_ms,
            sharpness=probe.sharpness,
        )
        if not decision.should_fire or decision.snap_index is None:
            if decision.reason == "pipeline_throttled":
                ctx.pipeline_throttled += 1
            elif decision.reason == "pipeline_budget_exhausted":
                ctx.pipeline_budget_exhausted += 1
            continue
        ctx.pipeline_fires_total += 1
        logger.info("[snap] track %d pipeline fire %d", tr.id, decision.snap_index)
        _fire_snap(ctx, tr, decision.snap_index)


def _fire_door(
    ctx: SessionContext, planner: SnapPlanner, probes: list[_TrackProbe], wall_ms: float
) -> None:
    """Door-zone decisions. The door sits outside the road polygon, so the
    trigger and pipeline paths never fire there; without this pass door users
    bank no 4K imagery at all."""
    for probe in probes:
        tr = probe.track
        decision = planner.consider_door(
            track_id=tr.id,
            bbox=probe.bbox,
            wall_ms=wall_ms,
            is_person=class_name(tr.class_id) == "person",
        )
        if not decision.should_fire or decision.snap_index is None:
            continue
        ctx.door_fires_total += 1
        logger.info("[snap] track %d door fire %d", tr.id, decision.snap_index)
        _fire_snap(ctx, tr, decision.snap_index)


def _plan_snaps(ctx: SessionContext, frame: np.ndarray, frame_idx: int) -> None:
    """Decide and submit this frame's 4K snaps.

    Only a track seen on this frame can ask for one. Its box and sharpness
    are measured once (:func:`_probe_visible_tracks`), then three decision
    passes run over them in a fixed order: every track's trigger, then every
    track's pipeline fire, then the door zone. The passes stay separate on
    purpose. The snapshotter drops a submit once ``max_concurrent`` snaps are
    in flight, so the order of submits across tracks decides which fire is
    lost: with whole passes, one car's pipeline fire on this frame can never
    take the slot another car's trigger crossing needed.
    """
    _maybe_lazy_init_planner(ctx)
    planner = ctx.planner
    if planner is None or ctx.snapshotter is None:
        return
    probes = _probe_visible_tracks(ctx, frame)
    _fire_triggers(ctx, planner, probes, frame_idx)
    wall_ms = time.monotonic() * 1000.0
    _fire_pipeline(ctx, planner, probes, frame_idx, wall_ms)
    if ctx.door_zone is not None:
        _fire_door(ctx, planner, probes, wall_ms)


def _timed_track(yolo: Any, image: np.ndarray) -> tuple[list[Detection], float]:
    """Detect and track on one image; also returns how long that took, in ms.

    Timed here, on the worker thread, because the event loop may be busy when
    the result comes back, and that wait is not the detector's.
    """
    started = time.perf_counter()
    detections = yolo.track(image)
    return detections, (time.perf_counter() - started) * 1000.0


async def process_frame(ctx: SessionContext, frame: QueuedFrame) -> None:
    """One frame's worth of work; mutates ``ctx`` in place.

    Awaits the inference call (``run_in_executor``) so the event loop
    can service other tasks (snapshotter HTTP, dashboard, cleanup)
    during the ~10-50 ms inference window. Everything else is fast and
    happens inline.
    """
    started = time.perf_counter()
    image = frame.image
    ctx.frames_processed += 1
    if ctx.frame_h == 0:
        ctx.frame_h = int(image.shape[0])
        ctx.frame_w = int(image.shape[1])

    session_t = _compute_session_t(ctx, frame)

    if await _update_ir(ctx, image):
        return

    # Inference off the event loop.
    loop = asyncio.get_running_loop()
    dets, infer_ms = await loop.run_in_executor(None, _timed_track, ctx.yolo, image)
    ctx.frames_inferred += 1

    # TrackBuffer ingest + expirations.
    expired = ctx.buffer.ingest(dets, frame.idx, session_t, image)
    for tr in expired:
        finalize_track(ctx, tr)

    _plan_snaps(ctx, image, frame.idx)

    # Idle HTML regen. Rendered here (cheap), written by a worker thread.
    now = time.monotonic()
    idle = ctx.config.output.html_idle_seconds
    if ctx.html_dirty and (now - ctx.last_finalize_mono) >= idle:
        start_html_write(ctx)

    if ctx.frames_inferred > 1:  # the first one also loads the model, which takes seconds
        ctx.frame_times.add(
            infer_ms=infer_ms,
            process_ms=(time.perf_counter() - started) * 1000.0,
            wait_ms=None if ctx.is_file_source else (started - frame.read_perf) * 1000.0,
        )


# ----------------------------------------------------------------------
# Frame producer (blocking source -> asyncio.Queue).


def _frame_sender(
    queue: asyncio.Queue[QueuedFrame | None],
    loop: asyncio.AbstractEventLoop,
    stop_event: threading.Event,
    *,
    is_file: bool,
    on_drop: Callable[[], None],
) -> Callable[[QueuedFrame | None], None]:
    """The way the reader's thread hands a frame to the tracker.

    A video file waits until there is room, so that every frame is processed.
    (Until 2026-12 it didn't, and ``batch`` skipped most of a file that decoded
    faster than the tracker ran.) A live camera can't wait: its new frame takes
    the place of the one still waiting.
    """

    def _replace_waiting(item: QueuedFrame | None) -> None:
        def _put() -> None:
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
                    on_drop()
            queue.put_nowait(item)

        loop.call_soon_threadsafe(_put)

    def _wait_for_room(item: QueuedFrame | None) -> None:
        if stop_event.is_set():
            return
        put = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
        while True:
            try:
                put.result(timeout=0.1)
                return
            except concurrent.futures.TimeoutError:
                if stop_event.is_set():  # nobody is taking frames any more
                    put.cancel()
                    return

    return _wait_for_room if is_file else _replace_waiting


def _produce_frames(
    src: FrameSource,
    queue: asyncio.Queue[QueuedFrame | None],
    loop: asyncio.AbstractEventLoop,
    stop_event: threading.Event,
    *,
    is_file: bool,
    max_backoff_s: float = 30.0,
    on_drop: Callable[[], None] = lambda: None,
) -> None:
    """Background-thread frame producer.

    Pushes a :class:`QueuedFrame` onto ``queue`` for each frame until the
    source ends (file EOF) or ``stop_event`` is set. For RTSP sources
    the generator returning is treated as a disconnect and we reopen
    with exponential backoff. Pushes ``None`` as a sentinel before
    returning so the consumer breaks out of ``await queue.get()``.

    ``on_drop`` is called on the event loop for every live frame thrown
    away because the consumer couldn't keep up. A file never drops one.
    """
    backoff = 1.0
    send = _frame_sender(queue, loop, stop_event, is_file=is_file, on_drop=on_drop)

    try:
        while not stop_event.is_set():
            try:
                src.open()
                backoff = 1.0
            except Exception as exc:
                if is_file:
                    logger.error("[runtime] source open failed: %s", exc)
                    break
                logger.warning(
                    "[runtime] source open failed: %s; retrying in %.1fs",
                    exc,
                    backoff,
                )
                if stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2.0, max_backoff_s)
                continue

            try:
                for idx, source_t, image in src.frames():
                    if stop_event.is_set():
                        break
                    send(QueuedFrame(idx, source_t, image))
            except Exception as exc:
                logger.warning("[runtime] source error: %s", exc)
            finally:
                with contextlib.suppress(Exception):
                    src.close()

            if is_file or stop_event.is_set():
                break
            logger.warning("[runtime] RTSP source ended; reconnecting in %.1fs", backoff)
            if stop_event.wait(backoff):
                break
            backoff = min(backoff * 2.0, max_backoff_s)
    finally:
        send(_END_OF_FRAMES)


# ----------------------------------------------------------------------
# Signal handlers.


def install_signal_handlers(loop: asyncio.AbstractEventLoop, shutdown_event: asyncio.Event) -> None:
    """Wire SIGTERM/SIGINT to ``shutdown_event.set()``.

    POSIX uses ``loop.add_signal_handler``. Windows raises
    ``NotImplementedError`` for that, so we fall back to ``signal.signal``
    with a thread-safe set via ``call_soon_threadsafe``.
    """

    def _set() -> None:
        shutdown_event.set()

    try:
        loop.add_signal_handler(signal.SIGTERM, _set)
        loop.add_signal_handler(signal.SIGINT, _set)
    except NotImplementedError:

        def _windows_handler(signum: int, frame: object) -> None:
            loop.call_soon_threadsafe(_set)

        signal.signal(signal.SIGTERM, _windows_handler)
        signal.signal(signal.SIGINT, _windows_handler)


# ----------------------------------------------------------------------
# Top-level orchestrator.


def _load_detector(config: StreetTrackerConfig) -> Any:
    """The YOLO engine with its tracker. Imported here because it needs torch."""
    from streettracker.inference.ultralytics_runner import UltralyticsTracker

    return UltralyticsTracker(
        config.inference.engine_path,
        conf=config.inference.conf_threshold,
        iou=config.inference.iou_threshold,
        class_filter=config.inference.vehicle_classes,
        input_size=config.inference.input_size,
    )


def _open_session(
    config: StreetTrackerConfig,
    output_root: Path,
    *,
    is_file: bool,
    yolo: Any,
    ir_detector: IRDetector | None,
) -> SessionContext:
    """Name the session, make its folder, open its logs and load what it runs
    with: the detector, the door zone and the state of the clocks."""
    output_root.mkdir(parents=True, exist_ok=True)
    t_start_wall = time.time()
    session_label = make_session_label(config.output.session_label_prefix, t_start_wall)
    paths = session_paths(output_root, session_label)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    logger.info("[runtime] session %s -> %s", session_label, paths["dir"])

    if yolo is None:
        yolo = _load_detector(config)
    if ir_detector is None:
        ir_detector = IRDetector()

    door_zone = DoorZone.load()
    if door_zone is not None:
        logger.info("door zone loaded: %d vertices", len(door_zone.polygon_frac))

    clocks = read_clocks()
    if clocks is not None and not clocks.locked:
        logger.warning(
            "[runtime] the GPU clock is not locked (%d to %d MHz), so each frame takes "
            "longer; scripts/setup_orin.sh --clocks-only locks it, now and at every boot",
            clocks.gpu_min_mhz,
            clocks.gpu_max_mhz,
        )

    return SessionContext(
        config=config,
        output_dir=paths["dir"],
        session_label=session_label,
        t_start_wall=t_start_wall,
        t_start_mono=time.monotonic(),
        yolo=yolo,
        ir=ir_detector,
        buffer=TrackBuffer(max_misses=config.tracking.max_misses),
        event_log=EventLog(paths["events_jsonl"]),
        is_file_source=is_file,
        ir_events_log=IREventLog(paths["ir_events_jsonl"]),
        trajectory_log=EventLog(paths["trajectories_jsonl"]),
        door_zone=door_zone,
        device_clocks=clocks,
    )


async def _start_services(
    ctx: SessionContext,
    http: aiohttp.ClientSession,
    output_root: Path,
    *,
    snapshotter: bool,
    dashboard: bool,
) -> asyncio.Task[None] | None:
    """Start what runs beside the tracker, as far as the caller and the config
    both want it: the snapshotter, the dashboard, and the task that deletes old
    snaps, which it returns."""
    config = ctx.config
    if config.snapshot.enabled and snapshotter:
        ctx.snapshotter = ReolinkSnapshotter(
            url=build_snap_url(
                config.camera.ip,
                config.ports.http,
                config.camera.username,
                config.camera.password,
            ),
            session=http,
            timeout_s=config.snapshot.timeout_s,
            max_concurrent=config.snapshot.max_concurrent,
        )
    if config.http.enabled and dashboard:
        ctx.dashboard = await start_dashboard(
            ctx.output_dir, host=config.http.host, port=config.http.port
        )
    if config.snapshot.keep_days > 0 and snapshotter:
        return asyncio.create_task(
            run_cleanup_task(
                output_root,
                interval_s=config.snapshot.cleanup_interval_s,
                keep_days=config.snapshot.keep_days,
            ),
            name="snap-cleanup",
        )
    return None


def _start_reader(
    ctx: SessionContext, source: FrameSource, stop_event: threading.Event
) -> tuple[asyncio.Queue[QueuedFrame | None], threading.Thread]:
    """Start reading ``source`` on a thread of its own. Returns the queue its
    frames arrive in, and the thread."""

    def _count_dropped_frame() -> None:
        ctx.frames_dropped += 1

    queue: asyncio.Queue[QueuedFrame | None] = asyncio.Queue(
        maxsize=_FILE_QUEUE_SIZE if ctx.is_file_source else _LIVE_QUEUE_SIZE
    )
    thread = threading.Thread(
        target=_produce_frames,
        args=(source, queue, asyncio.get_running_loop(), stop_event),
        kwargs={"is_file": ctx.is_file_source, "on_drop": _count_dropped_frame},
        name="frame-producer",
        daemon=True,
    )
    thread.start()
    return queue, thread


async def _close_session(
    ctx: SessionContext,
    cleanup_task: asyncio.Task[None] | None,
    *,
    grace_s: float,
    no_html: bool,
    no_json: bool,
) -> None:
    """Finalise what is still open, write the session's outputs and stop what
    runs beside the tracker. Stop the frames first."""
    # Drain any still-active tracks, bounded by grace_s.
    await _drain_active(ctx, grace_s=grace_s)
    # Close any open IR period so meta reflects a complete history.
    _close_open_ir_period(ctx)
    # Let a background page write finish first, so it can't land
    # after (and overwrite) the final page written below.
    await settle_html_write(ctx)
    # Final outputs (idempotent; safe even with empty record list).
    write_session_outputs(ctx, no_html=no_html, no_json=no_json)
    ctx.event_log.close()
    if ctx.ir_events_log is not None:
        ctx.ir_events_log.close()
    if ctx.trajectory_log is not None:
        ctx.trajectory_log.close()
    if cleanup_task is not None:
        cleanup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await cleanup_task
    if ctx.dashboard is not None:
        await ctx.dashboard.stop()


async def run_session(
    config: StreetTrackerConfig,
    source: FrameSource,
    *,
    output_root: Path | None = None,
    no_html: bool = False,
    no_json: bool = False,
    duration_s: float | None = None,
    shutdown_grace_s: float = 30.0,
    yolo: Any = None,
    ir_detector: IRDetector | None = None,
    enable_snapshotter: bool = True,
    enable_dashboard: bool = True,
) -> int:
    """Run the live session until source exhaustion, signal, or timeout.

    Returns the process exit code (0 on a clean stop, non-zero on
    unrecoverable error).

    Args:
        config: validated runtime config.
        source: opened/closeable :class:`FrameSource`.
        output_root: parent dir for session output. Defaults to
            ``config.output.dir``. A subdir named after the session
            label is created under this root.
        no_html: skip both idle and final HTML regen (useful for
            headless tests).
        no_json: skip ``data.json`` + ``meta.json`` + ``hourly.json``.
        duration_s: hard cap on session length, in seconds. ``None``
            means run until source EOF or signal.
        shutdown_grace_s: drain budget after shutdown_event fires.
        yolo: override the default ``UltralyticsTracker`` -- mostly
            for tests (the default constructs an Ultralytics instance,
            which requires torch + the engine file).
        ir_detector: override the default :class:`IRDetector`.
        enable_snapshotter: if False, skip the Reolink HTTP
            snapshotter (and its periodic cleanup task). Used by
            ``streettracker batch`` -- there's no live camera to fetch
            4K stills from. Combined with the config flag via AND, so
            ``config.snapshot.enabled=False`` still wins.
        enable_dashboard: if False, skip the built-in aiohttp
            dashboard. Used by ``streettracker batch`` -- nothing
            watches a one-off file run. Combined with the config flag
            via AND.
    """
    output_root = output_root or config.output.dir
    ctx = _open_session(
        config,
        output_root,
        is_file=bool(getattr(source, "is_file", False)),
        yolo=yolo,
        ir_detector=ir_detector,
    )
    shutdown_event = asyncio.Event()
    install_signal_handlers(asyncio.get_running_loop(), shutdown_event)

    # aiohttp session shared between the snapshotter and any future
    # subsystem that needs outbound HTTP. Owned by run_session.
    async with aiohttp.ClientSession() as http:
        cleanup_task = await _start_services(
            ctx,
            http,
            output_root,
            snapshotter=enable_snapshotter,
            dashboard=enable_dashboard,
        )
        stop_reading = threading.Event()
        queue, reader = _start_reader(ctx, source, stop_reading)
        deadline_mono = time.monotonic() + duration_s if duration_s is not None else None
        try:
            await _consumer_loop(ctx, queue, shutdown_event, deadline_mono)
        finally:
            # Stop the reader first so no new frames arrive during drain.
            stop_reading.set()
            await _close_session(
                ctx, cleanup_task, grace_s=shutdown_grace_s, no_html=no_html, no_json=no_json
            )
            reader.join(timeout=2.0)

    logger.info(
        "[runtime] session ended: %d frames (%d more dropped), %d records kept (of %d raw), "
        "%d html writes, %d IR periods",
        ctx.frames_processed,
        ctx.frames_dropped,
        len(ctx.records),
        ctx.raw_track_count,
        ctx.html_writes,
        len(ctx.ir_periods),
    )
    return 0


async def _consumer_loop(
    ctx: SessionContext,
    queue: asyncio.Queue[QueuedFrame | None],
    shutdown_event: asyncio.Event,
    deadline_mono: float | None,
) -> None:
    """Pull frames from the queue and run :func:`process_frame` until
    EOF, shutdown, or deadline. Pulled out so tests can drive it
    directly without spinning up the producer thread."""
    while True:
        if shutdown_event.is_set():
            logger.info("[runtime] shutdown event received; stopping consumer")
            return
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            logger.info("[runtime] duration cap reached; stopping consumer")
            return

        # Bound the get() so we periodically re-check shutdown_event /
        # deadline even when the producer stalls.
        try:
            frame = await asyncio.wait_for(queue.get(), timeout=0.5)
        except asyncio.TimeoutError:
            continue

        if frame is _END_OF_FRAMES:
            logger.info("[runtime] source ended; stopping consumer")
            return

        try:
            await process_frame(ctx, frame)
        except Exception:
            logger.exception("[runtime] frame %d processing failed", frame.idx)


async def _drain_active(ctx: SessionContext, *, grace_s: float) -> None:
    """Finalise the tracks still in flight at shutdown, on the event loop.

    It runs on the loop, not in a worker thread (as it did until 2026-11),
    for two reasons. A snap that is still landing updates its track from a
    callback on the loop, and finalising reads and renames the same snaps. And
    a thread that outlived its timeout would keep appending records while the
    session's outputs were being written.

    The last 4K snaps are given time to land first, so that the records list
    them: half of ``grace_s`` at most, though each ends by itself within
    ``snapshot.timeout_s``.

    Yields between tracks so other callbacks keep running. Bounded by
    ``grace_s`` (checked between tracks) so systemd doesn't SIGKILL the
    process mid-write: tracks not reached by then are dropped, and one track
    failing to finalise does not cost the rest, or the session's outputs.
    """
    deadline = time.monotonic() + grace_s
    if ctx.snapshotter is not None:
        await ctx.snapshotter.drain(timeout=grace_s / 2)
    tracks = ctx.buffer.flush()
    for done, tr in enumerate(tracks):
        if time.monotonic() >= deadline:
            logger.warning(
                "[runtime] drain exceeded %.0fs; %d of %d tracks not finalised",
                grace_s,
                len(tracks) - done,
                len(tracks),
            )
            return
        try:
            finalize_track(ctx, tr)
        except Exception:
            logger.exception("[runtime] finalising track %d at shutdown failed", tr.id)
        await asyncio.sleep(0)


def _close_open_ir_period(ctx: SessionContext) -> None:
    """If the IR detector is mid-period at shutdown, synthesize a
    closing entry so the meta JSON reflects a complete history.

    The detector itself only emits an :class:`IRPeriod` on the IR->day
    edge, but a session shutdown mid-night should still record what
    happened, so the open period is closed here at the current time.

    Also records the synthetic close on the IR events sidecar so a
    subsequent SIGKILL during ``write_session_outputs`` still leaves
    a complete on-disk transition history.
    """
    start_unix = ctx.ir.open_period_start_unix
    if start_unix is None:
        return
    end_unix = time.time()
    ctx.ir_periods.append(
        IRPeriod(
            start=format_wall(start_unix),
            end=format_wall(end_unix),
            duration_s=round(end_unix - start_unix, 1),
        )
    )
    if ctx.ir_events_log is not None:
        ctx.ir_events_log.append_end(end_unix)


__all__ = [
    "QueuedFrame",
    "SessionContext",
    "build_session_meta",
    "finalize_track",
    "install_signal_handlers",
    "make_session_label",
    "process_frame",
    "run_session",
    "session_paths",
    "settle_html_write",
    "start_html_write",
    "write_html",
    "write_session_outputs",
]
