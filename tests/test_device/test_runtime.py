"""Coverage for ``streettracker.device.runtime``.

The live session loop integrates inference, tracking, snap planning,
the snapshotter, the dashboard, and signal handling. The full
end-to-end path requires Ultralytics + TensorRT + a real Reolink and
is verified by manual smoke on the Orin (per the CLAUDE.md phase plan).

These tests cover the *integratable* pieces:

* pure helpers (``make_session_label``, ``session_paths``,
  ``build_session_meta``, ``_bbox_center_sharpness``);
* ``finalize_track``: turns a buffered track into a TrackRecord +
  EventLog write + summary HTML invalidation;
* ``process_frame``: per-frame body with a stub inference engine, IR
  detector, and TrackBuffer;
* ``_consumer_loop``: graceful shutdown via shutdown_event, deadline
  cap, EOF sentinel;
* ``_produce_frames``: fake source -> queue -> sentinel; a file waits
  for room, a live source replaces the waiting frame; RTSP reconnect
  after disconnect;
* ``write_session_outputs``: data.json / meta.json / hourly.json
  payload shape;
* ``_close_open_ir_period``: synthesises the closing entry at shutdown
  mid-night.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from streettracker.common import output as output_mod
from streettracker.common import summary as summary_mod
from streettracker.common.config import StreetTrackerConfig
from streettracker.common.door_zone import DoorZone
from streettracker.common.fileio import JsonLines
from streettracker.common.output import EventLog, IREventLog
from streettracker.common.schema import DeviceClocks, TrackRecord
from streettracker.common.session_files import SessionFiles
from streettracker.common.types import Detection
from streettracker.device import runtime as runtime_mod
from streettracker.device.ir_detector import IRDetector
from streettracker.device.runtime import (
    QueuedFrame,
    SessionContext,
    _bbox_center_sharpness,
    _close_open_ir_period,
    _consumer_loop,
    _drain_active,
    _fire_snap,
    _main_snap_path,
    _maybe_lazy_init_planner,
    _produce_frames,
    _rename_snap_file,
    build_session_meta,
    finalize_track,
    install_signal_handlers,
    make_session_label,
    process_frame,
    session_paths,
    settle_html_write,
    start_html_write,
    write_html,
    write_session_outputs,
)
from streettracker.device.snap_planner import (
    RoadGateConfig,
    SnapDecision,
    SnapPlanner,
    SnapPlannerConfig,
)
from streettracker.device.snapshotter import ReolinkSnapshotter, SnapshotStats
from streettracker.device.track_buffer import (
    BufferedTrack,
    CropSample,
    MotionPoint,
    TrackBuffer,
)

from ..record_shapes import assert_files_fit

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_CONFIG = REPO_ROOT / "configs" / "camera.example.json"

# Avoid Windows epoch-near-zero issues in format_wall.
_T0_WALL = 1_779_792_000.0
_FRAME_H, _FRAME_W = 360, 640


def _frame(value: int = 100) -> np.ndarray:
    return np.full((_FRAME_H, _FRAME_W, 3), value, dtype=np.uint8)


def _load_example_config() -> StreetTrackerConfig:
    return StreetTrackerConfig.from_json_file(EXAMPLE_CONFIG)


def _build_ctx(tmp_path: Path) -> SessionContext:
    """Construct a SessionContext bound to ``tmp_path`` for output."""
    cfg = _load_example_config()
    output_dir = tmp_path / "session_test"
    output_dir.mkdir()
    return SessionContext(
        config=cfg,
        output_dir=output_dir,
        session_label="session_test",
        t_start_wall=_T0_WALL,
        t_start_mono=time.monotonic(),
        yolo=_StubYolo(),
        ir=IRDetector(),
        buffer=TrackBuffer(max_misses=cfg.tracking.max_misses),
        event_log=EventLog(output_dir / "events.jsonl"),
        is_file_source=False,
    )


class _StubYolo:
    """Stand-in for UltralyticsTracker. Returns a configurable detection list."""

    def __init__(self, *, returns: list[Detection] | None = None) -> None:
        self.returns = returns if returns is not None else []
        self.calls: list[np.ndarray] = []

    def track(self, frame: np.ndarray) -> list[Detection]:
        self.calls.append(frame)
        return list(self.returns)


# ----------------------------------------------------------------------
# Pure helpers.


def test_make_session_label_uses_local_time_format() -> None:
    label = make_session_label("session", _T0_WALL)
    assert label.startswith("session_")
    # YYYYMMDD_HHMMSS -- 15 chars after the prefix.
    suffix = label[len("session_") :]
    assert len(suffix) == 15
    assert suffix[8] == "_"
    assert suffix[:8].isdigit()
    assert suffix[9:].isdigit()


def test_session_paths_returns_full_set_under_root(tmp_path: Path) -> None:
    paths = session_paths(tmp_path, "session_abc")
    assert paths["dir"] == tmp_path / "session_abc"
    assert paths["events_jsonl"].name == "session_abc_events.jsonl"
    assert paths["trajectories_jsonl"].name == "session_abc_trajectories.jsonl"
    assert paths["data_json"].name == "session_abc_data.json"
    assert paths["meta_json"].name == "session_abc_meta.json"
    assert paths["hourly_json"].name == "session_abc_hourly.json"
    assert paths["summary_html"].name == "session_abc_summary.html"
    assert paths["heartbeat"].name == ".heartbeat"


def test_build_session_meta_reflects_counters(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frames_processed = 1234
    meta = build_session_meta(ctx)
    assert meta.session_label == "session_test"
    assert meta.frames_processed == 1234
    assert meta.session_start_unix == pytest.approx(_T0_WALL)


def test_bbox_center_sharpness_handles_zero_bboxes() -> None:
    f = _frame()
    # A degenerate bbox shrinks to nothing under the 20% inset.
    assert _bbox_center_sharpness(f, (100.0, 100.0, 100.0, 100.0)) is None
    # A reasonable bbox yields a finite number.
    score = _bbox_center_sharpness(f, (100.0, 100.0, 200.0, 200.0))
    assert score is not None
    assert score >= 0.0


def test_bbox_center_sharpness_clamps_outside_frame_to_none() -> None:
    f = _frame()
    # Entirely off-frame -> no usable region.
    assert _bbox_center_sharpness(f, (_FRAME_W + 50.0, 100.0, _FRAME_W + 100.0, 200.0)) is None


def test_bbox_center_sharpness_clamps_to_frame() -> None:
    f = _frame()
    # Bbox overruns the frame; inset must still produce a valid region.
    score = _bbox_center_sharpness(f, (-50.0, -50.0, 200.0, 200.0))
    assert score is not None


def test_main_snap_path_includes_prefix_and_index(tmp_path: Path) -> None:
    p = _main_snap_path(tmp_path, "vehicle", 7, 3)
    assert p.name == "vehicle_7_main_3.jpg"
    assert p.parent == tmp_path


def test_main_snap_path_uses_person_prefix(tmp_path: Path) -> None:
    p = _main_snap_path(tmp_path, "person", 99, 1)
    assert p.name == "person_99_main_1.jpg"


# ----------------------------------------------------------------------
# Class-flip rename: BotSORT can reassign a track's class mid-life, so
# the 4K snap path (built at fire time) may disagree with the record's
# asset_prefix (built at finalize time). _rename_snap_file + the
# finalize-time sweep in finalize_track reconcile this.


def test_rename_snap_file_renames_when_destination_free(tmp_path: Path) -> None:
    src = tmp_path / "person_4463_main_1.jpg"
    src.write_bytes(b"fake-jpeg")
    assert _rename_snap_file(tmp_path, 4463, 1, "person", "vehicle") is True
    assert not src.exists()
    assert (tmp_path / "vehicle_4463_main_1.jpg").exists()


def test_rename_snap_file_noops_when_source_missing(tmp_path: Path) -> None:
    assert _rename_snap_file(tmp_path, 1, 1, "person", "vehicle") is False


def test_rename_snap_file_refuses_to_overwrite(tmp_path: Path) -> None:
    src = tmp_path / "person_1_main_1.jpg"
    src.write_bytes(b"old")
    dst = tmp_path / "vehicle_1_main_1.jpg"
    dst.write_bytes(b"new")
    assert _rename_snap_file(tmp_path, 1, 1, "person", "vehicle") is False
    assert src.read_bytes() == b"old"
    assert dst.read_bytes() == b"new"


def _moving_track_with_id(track_id: int, class_id: int) -> BufferedTrack:
    tr = BufferedTrack(id=track_id, class_id=class_id)
    for i, (t, cx) in enumerate([(0.0, 100.0), (1.0, 300.0), (2.0, 500.0)]):
        tr.points.append(
            MotionPoint(
                frame_idx=i,
                t=t,
                cx=cx,
                cy=200.0,
                x1=cx - 50,
                y1=150,
                x2=cx + 50,
                y2=250,
                score=0.9,
            )
        )
    return tr


def test_finalize_renames_snaps_fired_under_old_class(tmp_path: Path) -> None:
    """Track fires snaps as person, then converges to vehicle.
    Saved files must be renamed at finalize so the record's asset_prefix
    matches the on-disk names."""
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    tr = _moving_track_with_id(4463, class_id=2)  # finalizes as vehicle
    # Simulate two successful snap fires from when the track was still
    # classed as person.
    tr.snap_fire_prefixes[1] = "person"
    tr.snap_fire_prefixes[2] = "person"
    tr.snap_saved_indexes.update({1, 2})
    for n in (1, 2):
        (ctx.output_dir / f"person_4463_main_{n}.jpg").write_bytes(b"x")

    finalize_track(ctx, tr)

    # Saved snaps are now under vehicle_*.
    assert (ctx.output_dir / "vehicle_4463_main_1.jpg").exists()
    assert (ctx.output_dir / "vehicle_4463_main_2.jpg").exists()
    assert not (ctx.output_dir / "person_4463_main_1.jpg").exists()
    assert not (ctx.output_dir / "person_4463_main_2.jpg").exists()
    # Record reflects vehicle prefix -- aligns with the renamed files.
    assert len(ctx.records) == 1
    assert ctx.records[0].asset_prefix == "vehicle"


def test_finalize_skips_rename_when_no_class_flip(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    tr = _moving_track_with_id(1, class_id=2)
    tr.snap_fire_prefixes[1] = "vehicle"
    tr.snap_saved_indexes.add(1)
    (ctx.output_dir / "vehicle_1_main_1.jpg").write_bytes(b"x")

    finalize_track(ctx, tr)

    assert (ctx.output_dir / "vehicle_1_main_1.jpg").exists()
    assert ctx.records[0].asset_prefix == "vehicle"


def test_fire_snap_captures_bbox_from_last_motion_point(tmp_path: Path) -> None:
    """_fire_snap must persist the BotSORT-tracked sub-stream bbox at
    fire time into ``BufferedTrack.snap_fire_bboxes`` so finalize can
    fold it into the TrackRecord. The bbox is the last motion point's
    (x1, y1, x2, y2) -- analysis-side ALPR reads it back, scales into
    4K coords, and uses it to target the tracked vehicle."""

    class _StubTask:
        def add_done_callback(self, _cb: Any) -> None:
            pass

        def result(self) -> bool:
            return False  # _on_done short-circuits

    class _StubSnapshotter:
        def submit(self, _path: Path) -> _StubTask:
            return _StubTask()

    ctx = _build_ctx(tmp_path)
    ctx.snapshotter = cast("Any", _StubSnapshotter())
    # last motion point is at cx=500 -> bbox (450, 150, 550, 250)
    tr = _moving_track_with_id(7, class_id=2)

    _fire_snap(ctx, tr, snap_index=3)

    assert tr.snap_fire_bboxes[3] == (450, 150, 550, 250)


def test_fire_snap_skips_bbox_when_no_motion_points(tmp_path: Path) -> None:
    """Defensive: a track that has no motion points yet shouldn't crash
    fire-time. Shouldn't actually happen at runtime (the planner needs
    at least one detection to decide to fire) but the guard keeps the
    invariant clean."""

    class _StubTask:
        def add_done_callback(self, _cb: Any) -> None:
            pass

        def result(self) -> bool:
            return False

    class _StubSnapshotter:
        def submit(self, _path: Path) -> _StubTask:
            return _StubTask()

    ctx = _build_ctx(tmp_path)
    ctx.snapshotter = cast("Any", _StubSnapshotter())
    tr = BufferedTrack(id=11, class_id=2)  # no MotionPoints

    _fire_snap(ctx, tr, snap_index=1)

    assert tr.snap_fire_bboxes == {}


# ----------------------------------------------------------------------
# finalize_track


def _moving_track() -> BufferedTrack:
    tr = BufferedTrack(id=42, class_id=2)
    for i, (t, cx) in enumerate([(0.0, 100.0), (1.0, 300.0), (2.0, 500.0)]):
        tr.points.append(
            MotionPoint(
                frame_idx=i,
                t=t,
                cx=cx,
                cy=200.0,
                x1=cx - 50,
                y1=150,
                x2=cx + 50,
                y2=250,
                score=0.9,
            )
        )
    return tr


def test_finalize_track_writes_record_to_event_log(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    ctx.config = ctx.config  # parity -- no mutation
    tr = _moving_track()
    finalize_track(ctx, tr)
    # Record landed in memory + EventLog (jsonl).
    assert len(ctx.records) == 1
    assert ctx.records[0].track_id == 42
    ctx.event_log.close()
    events_jsonl = ctx.output_dir / "events.jsonl"
    assert events_jsonl.exists()
    line = events_jsonl.read_text(encoding="utf-8").strip()
    assert json.loads(line)["track_id"] == 42


def test_finalize_track_writes_trajectory_sidecar(tmp_path: Path) -> None:
    """A kept track also writes its decimated bbox trajectory to the
    trajectory log, keyed by track id with the first bbox's wall time."""
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    ctx.trajectory_log = EventLog(ctx.output_dir / "trajectories.jsonl")
    tr = _moving_track()
    finalize_track(ctx, tr)
    ctx.trajectory_log.close()
    rows = list(JsonLines(ctx.output_dir / "trajectories.jsonl").rows())
    assert len(rows) == 1
    row = rows[0]
    assert row["track_id"] == 42
    assert row["t0_unix"] == round(_T0_WALL + tr.points[0].t, 3)
    assert row["points"][0][0] == 0.0
    assert row["points"][-1][1:] == [
        int(tr.points[-1].x1),
        int(tr.points[-1].y1),
        int(tr.points[-1].x2),
        int(tr.points[-1].y2),
    ]


def test_finalize_track_dropped_track_writes_no_trajectory(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    ctx.trajectory_log = EventLog(ctx.output_dir / "trajectories.jsonl")
    tr = BufferedTrack(id=1, class_id=2)
    tr.points.append(
        MotionPoint(frame_idx=0, t=0.0, cx=100, cy=100, x1=80, y1=80, x2=120, y2=120, score=0.9)
    )
    finalize_track(ctx, tr)
    ctx.trajectory_log.close()
    assert list(JsonLines(ctx.output_dir / "trajectories.jsonl").rows()) == []


def test_finalize_track_marks_html_dirty(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    assert ctx.html_dirty is False
    finalize_track(ctx, _moving_track())
    assert ctx.html_dirty is True


def test_finalize_track_drops_short_tracks(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    tr = BufferedTrack(id=1, class_id=2)
    # Only one point -> compute_attributes returns None.
    tr.points.append(
        MotionPoint(frame_idx=0, t=0.0, cx=100, cy=100, x1=80, y1=80, x2=120, y2=120, score=0.9)
    )
    finalize_track(ctx, tr)
    assert ctx.records == []
    # html_dirty stays False because nothing was kept.
    assert ctx.html_dirty is False
    # But raw_track_count still ticks (NanoTracker parity).
    assert ctx.raw_track_count == 1


def _planner_with(road_gate: RoadGateConfig | None) -> SnapPlanner:
    return SnapPlanner(_FRAME_W, _FRAME_H, SnapPlannerConfig(road_gate=road_gate))


def test_finalize_counts_the_snaps_of_a_track_the_road_gate_followed(tmp_path: Path) -> None:
    """The counts are for the session's distributions, and only a road gate
    measures them. The planner forgets the track either way."""
    whole_picture = RoadGateConfig(
        polygon_frac=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        trigger_t_prime=[0.5],
        pipeline_interval_ms=400,
    )
    tr = _moving_track()
    for name, gate, seen, counts in [
        ("followed", whole_picture, True, [1]),
        ("never seen", whole_picture, False, []),
        ("no road gate", None, True, []),
    ]:
        (tmp_path / name).mkdir()
        ctx = _build_ctx(tmp_path / name)
        ctx.frame_w, ctx.frame_h = _FRAME_W, _FRAME_H
        ctx.snapshotter = _make_stub_snapshotter()
        ctx.planner = _planner_with(gate)
        if seen:
            for ms in (1000.0, 1300.0):
                ctx.planner.consider_pipeline(tr.id, (250.0, 150.0, 350.0, 250.0), 0, ms)
        finalize_track(ctx, tr)
        assert (name, ctx.per_track_fires_total) == (name, counts)
        assert (name, len(ctx.per_track_time_in_band_ms)) == (name, len(counts))
        assert (name, ctx.planner.track_pipeline_stats(tr.id)) == (name, None)
        assert (name, len(ctx.records)) == (name, 1)
        ctx.event_log.close()


def _paint(colour: tuple[int, int, int], h: int, w: int) -> np.ndarray:
    """A crop in one colour (BGR)."""
    return np.full((h, w, 3), colour, dtype=np.uint8)


@pytest.mark.parametrize("has_hq", [True, False])
def test_finalize_picks_the_pictures_of_a_track(tmp_path: Path, has_hq: bool) -> None:
    """The colour comes from the largest crop that isn't cut off by the edge,
    the tile is the crop from the middle of the pass, and the large picture is
    saved when there is one."""
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    red, blue = (30, 30, 200), (200, 60, 30)
    tr = _moving_track()
    tr.crops = [
        CropSample(t=0.0, score=0.9, crop=_paint(blue, 300, 300), on_edge=True),
        CropSample(t=0.9, score=0.9, crop=_paint(blue, 100, 120), on_edge=False),
        CropSample(t=1.9, score=0.9, crop=_paint(red, 150, 200), on_edge=False),
    ]
    tr.hq_best_crop = _paint(red, 60, 80) if has_hq else None
    finalize_track(ctx, tr)

    assert [r.color for r in ctx.records] == ["red"]
    saved = {p.name for p in ctx.output_dir.glob("*.jpg")}
    assert saved == {"vehicle_42.jpg"} | ({"vehicle_42_hq.jpg"} if has_hq else set())
    from PIL import Image

    with Image.open(ctx.output_dir / "vehicle_42.jpg") as tile:
        assert tile.size == (120, 100)

    # Every crop cut off by the edge: they are all there is to go by.
    for crop in tr.crops:
        crop.on_edge = True
    finalize_track(ctx, tr)
    assert ctx.records[-1].color == "blue"


def test_finalize_saves_no_tiles_when_told_not_to(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    ctx.config = dataclasses.replace(
        ctx.config, output=dataclasses.replace(ctx.config.output, save_thumbnails=False)
    )
    tr = _moving_track()
    tr.crops = [CropSample(t=0.0, score=0.9, crop=_paint((30, 30, 200), 150, 200), on_edge=False)]
    tr.hq_best_crop = _paint((30, 30, 200), 60, 80)
    finalize_track(ctx, tr)
    assert [r.color for r in ctx.records] == ["red"]
    assert list(ctx.output_dir.glob("*.jpg")) == []


# ----------------------------------------------------------------------
# process_frame -- per-frame logic with stubbed inference + IR detector.


async def test_process_frame_runs_inference_when_not_in_ir(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.yolo = _StubYolo(returns=[Detection(100, 100, 200, 200, 0.9, 2, track_id=1)])
    await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))
    assert ctx.frames_processed == 1
    assert ctx.frames_inferred == 1
    # The detection was ingested into the buffer.
    assert len(ctx.buffer.active()) == 1


async def test_process_frame_skips_inference_in_ir_mode(tmp_path: Path) -> None:
    """A fresh detector is in day mode, but once we force it in we
    should observe inference skipped."""
    ctx = _build_ctx(tmp_path)
    stub = _StubYolo()
    ctx.yolo = stub
    # Force the detector into IR mode by feeding all-IR frames through
    # its history. Default hysteresis_frames=30.
    ir_frame = np.full((_FRAME_H, _FRAME_W, 3), 80, dtype=np.uint8)
    for i in range(35):
        ctx.ir.update(ir_frame, _T0_WALL + i)
    assert ctx.ir.in_ir_mode is True
    await process_frame(ctx, QueuedFrame(0, 0.0, ir_frame))
    assert ctx.frames_inferred == 0
    assert stub.calls == []
    # Nothing was inferred, so there is no inference time to report.
    meta = build_session_meta(ctx)
    assert (meta.frame_times, meta.avg_infer_ms) == (None, 0.0)


@pytest.mark.parametrize(("is_file", "expected"), [(False, 12.5), (True, 3.2)])
async def test_a_frame_is_dated_by_its_reading_or_the_files_own_time(
    tmp_path: Path, is_file: bool, expected: float
) -> None:
    """A live frame counts from when it was read, however long it then waited
    for the tracker; a video file has its own timeline."""
    ctx = _build_ctx(tmp_path)
    ctx.is_file_source = is_file
    ctx.yolo = _StubYolo(returns=[Detection(100, 100, 200, 200, 0.9, 2, track_id=1)])
    await process_frame(ctx, QueuedFrame(0, 3.2, _frame(), read_unix=_T0_WALL + 12.5))
    [track] = ctx.buffer.active()
    assert track.points[0].t == pytest.approx(expected)


async def test_frame_times_cover_the_session_but_not_the_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first frame loads the model, 5 s here, and is left out. The mean is
    that of all the others: 60 ms. The moving average of about the last second
    that stood here until 2026-12 would give 69."""
    took = iter([5000.0, *[50.0] * 18, *[150.0] * 2])
    monkeypatch.setattr(runtime_mod, "_timed_track", lambda _yolo, _image: ([], next(took)))
    ctx = _build_ctx(tmp_path)
    for i in range(21):
        read = time.perf_counter() - 0.25  # each has waited a quarter of a second
        await process_frame(ctx, QueuedFrame(i, i / 10, _frame(), read_perf=read))
    meta = build_session_meta(ctx)
    times = meta.frame_times
    assert times is not None
    assert times["infer"] == {
        "n": 20,
        "p50_ms": 50.0,
        "p90_ms": 150.0,
        "max_ms": 150.0,
        "mean_ms": 60.0,
    }
    assert meta.avg_infer_ms == 60.0
    assert times["wait"]["n"] == times["process"]["n"] == 20
    assert 250.0 <= times["wait"]["p50_ms"] < 1000.0


async def test_a_file_has_no_waiting_time(tmp_path: Path) -> None:
    """Its reader waits for the tracker, so the number would mean nothing."""
    ctx = _build_ctx(tmp_path)
    ctx.is_file_source = True
    for i in range(3):
        await process_frame(ctx, QueuedFrame(i, i / 10, _frame()))
    times = build_session_meta(ctx).frame_times
    assert times is not None
    assert list(times) == ["infer", "process"]


async def test_the_detectors_time_is_part_of_the_frames(tmp_path: Path) -> None:
    class _SlowYolo(_StubYolo):
        def track(self, frame: np.ndarray) -> list[Detection]:
            time.sleep(0.03)
            return super().track(frame)

    ctx = _build_ctx(tmp_path)
    ctx.yolo = _SlowYolo()
    for i in range(3):
        await process_frame(ctx, QueuedFrame(i, i / 10, _frame()))
    times = build_session_meta(ctx).frame_times
    assert times is not None
    assert times["infer"]["p50_ms"] >= 29.0
    assert times["process"]["p50_ms"] >= times["infer"]["p50_ms"]


async def test_process_frame_first_frame_sets_dimensions(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.yolo = _StubYolo()
    assert ctx.frame_h == 0
    await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))
    assert ctx.frame_h == _FRAME_H
    assert ctx.frame_w == _FRAME_W


# ----------------------------------------------------------------------
# write_session_outputs -- final dump.


def test_write_session_outputs_creates_all_three_jsons(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    finalize_track(ctx, _moving_track())
    write_session_outputs(ctx, no_html=True, no_json=False)

    paths = session_paths(tmp_path, "session_test")
    assert paths["data_json"].exists()
    assert paths["meta_json"].exists()
    assert paths["hourly_json"].exists()

    data = json.loads(paths["data_json"].read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["track_id"] == 42

    meta = json.loads(paths["meta_json"].read_text(encoding="utf-8"))
    assert meta["session_label"] == "session_test"

    hourly = json.loads(paths["hourly_json"].read_text(encoding="utf-8"))
    assert "hours" in hourly
    assert "ir_periods" in hourly


def test_what_a_session_leaves_fits_the_record_types(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    files = SessionFiles(ctx.output_dir)
    ctx.event_log, ctx.trajectory_log = EventLog(files.events), EventLog(files.trajectories)
    infrared = IREventLog(files.ir_events)
    infrared.append_start(_T0_WALL)
    infrared.append_end(_T0_WALL + 60)
    infrared.close()
    finalize_track(ctx, _moving_track())
    write_session_outputs(ctx, no_html=True, no_json=False)
    ctx.event_log.close()
    ctx.trajectory_log.close()
    written = ("events", "trajectories", "ir_events", "data", "meta", "hourly")
    assert_files_fit(ctx.output_dir, *written)


def test_write_session_outputs_respects_skip_flags(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    write_session_outputs(ctx, no_html=True, no_json=True)
    paths = session_paths(tmp_path, "session_test")
    assert not paths["data_json"].exists()
    assert not paths["meta_json"].exists()
    assert not paths["hourly_json"].exists()
    assert not paths["summary_html"].exists()


def test_write_session_outputs_writes_html_when_enabled(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    finalize_track(ctx, _moving_track())
    write_session_outputs(ctx, no_html=False, no_json=True)
    paths = session_paths(tmp_path, "session_test")
    assert paths["summary_html"].exists()
    assert ctx.html_writes >= 1


# ----------------------------------------------------------------------
# _close_open_ir_period


def test_close_open_ir_period_appends_synthetic_close(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    # Drive the IR detector into IR mode using the real wall clock as
    # the start timestamps -- _close_open_ir_period diffs against
    # ``time.time()`` for the end, which must be >= start to make sense.
    ir_frame = np.full((_FRAME_H, _FRAME_W, 3), 80, dtype=np.uint8)
    start = time.time() - 5.0  # 5 seconds in the past
    for i in range(35):
        ctx.ir.update(ir_frame, start + i * 0.01)
    assert ctx.ir.in_ir_mode is True

    assert ctx.ir_periods == []
    _close_open_ir_period(ctx)
    assert len(ctx.ir_periods) == 1
    period = ctx.ir_periods[0]
    assert period.end != period.start
    assert period.duration_s >= 0.0


def test_close_open_ir_period_noop_in_day_mode(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    assert ctx.ir.in_ir_mode is False
    _close_open_ir_period(ctx)
    assert ctx.ir_periods == []


# ----------------------------------------------------------------------
# IR events sidecar log -- crash-safety so a SIGKILL during an IR
# period doesn't lose the start timestamp.


async def test_process_frame_records_ir_transitions_to_sidecar(
    tmp_path: Path,
) -> None:
    """day -> IR transition appends a "start" line to the IR events log
    BEFORE meta.json would normally be written; IR -> day appends "end".
    The sidecar is what survives a SIGKILL between transitions."""
    ctx = _build_ctx(tmp_path)
    ctx.yolo = _StubYolo()
    sidecar = tmp_path / "ir_events.jsonl"
    ctx.ir_events_log = IREventLog(sidecar)

    # is_ir_frame treats a monochrome (channels-equal) frame as IR, so
    # _frame()/np.full both classify as IR regardless of value. A real
    # day frame needs per-channel variation above the detector's
    # channel_diff_threshold (default 8).
    day_frame = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)
    day_frame[:, :, 0] = 50
    day_frame[:, :, 1] = 100
    day_frame[:, :, 2] = 200

    # Drive into IR via the warm-up + 30 IR-frame history that the
    # detector wants. The state flip happens on the call that brings
    # history to ``hysteresis_frames``; we pre-fill 29 directly (so
    # the detector is one short of flipping), then call process_frame
    # for the 30th frame so the day -> IR transition fires inside
    # process_frame's code path and writes the "start" line.
    ir_frame = np.full((_FRAME_H, _FRAME_W, 3), 80, dtype=np.uint8)
    for i in range(29):
        ctx.ir.update(ir_frame, _T0_WALL + i)
    assert ctx.ir.in_ir_mode is False
    await process_frame(ctx, QueuedFrame(0, 0.0, ir_frame))
    assert ctx.ir.in_ir_mode is True

    # Now drive back to day via process_frame with a day-bright frame.
    for i in range(35):
        await process_frame(ctx, QueuedFrame(i + 1, 0.0, day_frame))
    assert ctx.ir.in_ir_mode is False

    ctx.ir_events_log.close()
    events = list(JsonLines(sidecar).rows())
    kinds = [e["event"] for e in events]
    # One day -> IR, one IR -> day.
    assert "start" in kinds
    assert "end" in kinds
    # First "start" precedes first "end" in file order.
    assert kinds.index("start") < kinds.index("end")


def test_close_open_ir_period_writes_end_to_sidecar(tmp_path: Path) -> None:
    """A graceful shutdown synthesises the closing IRPeriod for meta.json
    and must record the synthetic "end" on the sidecar too, so a
    subsequent SIGKILL during write_session_outputs can't lose it."""
    ctx = _build_ctx(tmp_path)
    sidecar = tmp_path / "ir_events.jsonl"
    ctx.ir_events_log = IREventLog(sidecar)

    ir_frame = np.full((_FRAME_H, _FRAME_W, 3), 80, dtype=np.uint8)
    start = time.time() - 5.0
    for i in range(35):
        ctx.ir.update(ir_frame, start + i * 0.01)
    assert ctx.ir.in_ir_mode is True
    _close_open_ir_period(ctx)
    ctx.ir_events_log.close()

    events = list(JsonLines(sidecar).rows())
    # _close_open_ir_period only writes the "end" -- the "start" would
    # have been written by process_frame at the day -> IR transition,
    # which this test bypasses.
    assert len(events) == 1
    assert events[0]["event"] == "end"


# ----------------------------------------------------------------------
# _consumer_loop -- the inner async pull-and-process loop.


async def test_consumer_loop_stops_on_eof_sentinel(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.yolo = _StubYolo()
    q: asyncio.Queue[Any] = asyncio.Queue()
    await q.put(QueuedFrame(0, 0.0, _frame()))
    await q.put(None)  # EOF sentinel
    shutdown = asyncio.Event()
    await asyncio.wait_for(_consumer_loop(ctx, q, shutdown, deadline_mono=None), timeout=5.0)
    assert ctx.frames_processed == 1


async def test_consumer_loop_stops_on_shutdown_event(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.yolo = _StubYolo()
    q: asyncio.Queue[Any] = asyncio.Queue()
    shutdown = asyncio.Event()
    shutdown.set()  # already flipped
    await asyncio.wait_for(_consumer_loop(ctx, q, shutdown, deadline_mono=None), timeout=2.0)
    assert ctx.frames_processed == 0


async def test_consumer_loop_stops_on_deadline(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.yolo = _StubYolo()
    q: asyncio.Queue[Any] = asyncio.Queue()
    shutdown = asyncio.Event()
    # Deadline already in the past.
    await asyncio.wait_for(
        _consumer_loop(ctx, q, shutdown, deadline_mono=time.monotonic() - 1.0),
        timeout=2.0,
    )
    assert ctx.frames_processed == 0


async def test_consumer_loop_continues_after_frame_processing_error(
    tmp_path: Path,
) -> None:
    """A bug in process_frame should be logged, not kill the loop."""
    ctx = _build_ctx(tmp_path)

    class _Boom:
        def track(self, _frame: np.ndarray) -> list[Detection]:
            raise RuntimeError("boom")

    ctx.yolo = _Boom()
    q: asyncio.Queue[Any] = asyncio.Queue()
    await q.put(QueuedFrame(0, 0.0, _frame()))
    await q.put(None)
    await asyncio.wait_for(_consumer_loop(ctx, q, asyncio.Event(), deadline_mono=None), timeout=5.0)
    # Loop did not crash; frame was counted as processed (counter ticks
    # before inference, matching NanoTracker semantics).
    assert ctx.frames_processed == 1


# ----------------------------------------------------------------------
# _produce_frames -- background thread, file-EOF behaviour.


class _FakeSource:
    """Minimal FrameSource for the producer tests. Configurable behaviour.

    The test inspects ``opens`` to confirm reconnect attempts; the
    ``raise_on_iter`` toggle simulates a mid-stream RTSP disconnect.
    """

    def __init__(
        self,
        frames: list[tuple[int, float, np.ndarray]],
        *,
        is_file: bool = True,
        raise_on_iter: bool = False,
    ) -> None:
        self._frames = frames
        self.is_file = is_file
        self.fps = 0.0
        self.opens = 0
        self.closes = 0
        self._raise_on_iter = raise_on_iter

    def open(self) -> None:
        self.opens += 1

    def frames(self):  # type: ignore[no-untyped-def]
        if self._raise_on_iter:
            raise RuntimeError("simulated rtsp disconnect")
        yield from self._frames

    def close(self) -> None:
        self.closes += 1


def _start_reader(
    src: _FakeSource, q: asyncio.Queue[Any], stop: threading.Event, **kwargs: Any
) -> threading.Thread:
    """``_produce_frames`` on a thread of its own. A daemon, as in run_session:
    a reader that never stops must fail its test, not hang the whole run."""
    thread = threading.Thread(
        target=_produce_frames,
        args=(src, q, asyncio.get_running_loop(), stop),
        kwargs=kwargs,
        daemon=True,
    )
    thread.start()
    return thread


async def _until(condition: Callable[[], bool]) -> None:
    """Let another thread get somewhere; 3 s at most."""
    for _ in range(300):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("waited 3 s in vain")


def _drain_queue(q: asyncio.Queue[Any]) -> list[Any]:
    """Sync-drain an asyncio.Queue (only safe when no consumer is awaiting)."""
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except asyncio.QueueEmpty:
            break
    return out


async def test_produce_frames_file_eof_emits_sentinel() -> None:
    q: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
    src = _FakeSource([(0, 0.0, _frame()), (1, 0.04, _frame())], is_file=True)
    stop = threading.Event()
    thread = _start_reader(src, q, stop, is_file=True)
    first, second, sentinel = [await asyncio.wait_for(q.get(), timeout=3.0) for _ in range(3)]
    # Off the loop: the thread hears from the loop that its last put is done.
    await asyncio.to_thread(thread.join, 3.0)
    assert not thread.is_alive()
    assert (first.idx, second.idx) == (0, 1)
    assert sentinel is None
    assert src.opens == 1
    assert src.closes == 1


async def test_a_file_waits_for_room_until_told_to_stop() -> None:
    """Nobody takes a frame. The reader fills the queue's two places and then
    stands still with the third frame in hand: it neither reads on nor throws
    a frame away. A stop still ends it."""

    class _Counted(_FakeSource):
        read = 0

        def frames(self):  # type: ignore[no-untyped-def]
            for item in self._frames:
                self.read += 1
                yield item

    q: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
    src = _Counted([(i, i / 10, _frame()) for i in range(10)])
    stop = threading.Event()
    dropped: list[int] = []
    thread = _start_reader(src, q, stop, is_file=True, on_drop=lambda: dropped.append(1))
    try:
        await _until(lambda: src.read == 3)
        await asyncio.sleep(0.05)
        assert src.read == 3
    finally:
        stop.set()
    await asyncio.to_thread(thread.join, 3.0)
    assert not thread.is_alive()
    assert [f.idx for f in _drain_queue(q)] == [0, 1]
    assert dropped == []


async def test_a_frame_is_stamped_when_it_is_read_not_when_it_is_taken() -> None:
    q: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    stop = threading.Event()
    before = time.time()
    thread = _start_reader(_FakeSource([(0, 0.0, _frame())]), q, stop, is_file=True)
    await _until(q.full)
    await asyncio.sleep(0.1)  # the frame waits in the queue meanwhile
    taken_unix, taken_perf = time.time(), time.perf_counter()
    frame = await asyncio.wait_for(q.get(), timeout=3.0)
    assert before <= frame.read_unix <= taken_unix - 0.05
    assert frame.read_perf <= taken_perf - 0.05
    assert await asyncio.wait_for(q.get(), timeout=3.0) is None
    await asyncio.to_thread(thread.join, 3.0)
    assert not thread.is_alive()


class _LiveBurst(_FakeSource):
    """A live source that sends its frames, then stops the producer.
    ``wait`` runs after each frame, on the producer's thread."""

    def __init__(self, n: int, stop: threading.Event, wait: Callable[[], object]) -> None:
        super().__init__([(i, i / 10, _frame()) for i in range(n)], is_file=False)
        self._stop, self._wait = stop, wait

    def frames(self):  # type: ignore[no-untyped-def]
        for item in self._frames:
            yield item
            self._wait()
        self._stop.set()


async def test_produce_frames_reports_each_frame_it_drops() -> None:
    """Nobody takes a frame, so five frames and the sentinel compete for the
    queue's two places: the oldest four frames go, and each is reported."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
    stop = threading.Event()
    dropped_on: list[asyncio.AbstractEventLoop] = []
    thread = _start_reader(
        _LiveBurst(5, stop, lambda: None),
        q,
        stop,
        is_file=False,
        on_drop=lambda: dropped_on.append(asyncio.get_running_loop()),
    )
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    await asyncio.sleep(0)
    last_frame, sentinel = _drain_queue(q)
    assert last_frame.idx == 4
    assert sentinel is None
    assert dropped_on == [loop] * 4  # on the loop, so counting needs no lock


async def test_produce_frames_drops_nothing_when_the_tracker_keeps_up() -> None:
    q: asyncio.Queue[Any] = asyncio.Queue(maxsize=1)
    stop = threading.Event()
    taken = threading.Semaphore(0)
    dropped: list[int] = []
    thread = _start_reader(
        _LiveBurst(5, stop, lambda: taken.acquire(timeout=3.0)),
        q,
        stop,
        is_file=False,
        on_drop=lambda: dropped.append(1),
    )
    seen = []
    while (item := await asyncio.wait_for(q.get(), timeout=3.0)) is not None:
        seen.append(item.idx)
        taken.release()
    thread.join(timeout=3.0)
    assert seen == [0, 1, 2, 3, 4]
    assert dropped == []


async def test_produce_frames_reopens_rtsp_on_disconnect() -> None:
    """RTSP source that raises mid-stream should trigger reconnect."""
    q: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
    src = _FakeSource([], is_file=False, raise_on_iter=True)
    stop = threading.Event()
    thread = _start_reader(src, q, stop, is_file=False, max_backoff_s=0.05)
    # The second attempt comes 1 s after the first failure.
    await _until(lambda: src.opens >= 2)
    stop.set()
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    await asyncio.sleep(0)
    assert src.opens >= 2
    items = _drain_queue(q)
    assert items[-1] is None


# ----------------------------------------------------------------------
# install_signal_handlers -- registers handlers without raising.


async def test_install_signal_handlers_returns_cleanly() -> None:
    """The Windows path uses ``signal.signal``; the POSIX path uses
    ``loop.add_signal_handler``. Either way the call must return
    without raising and the shutdown event must remain unset until
    actually signalled. We do *not* fire a real signal here -- that
    would interrupt the test runner -- only register and tear down."""
    loop = asyncio.get_running_loop()
    shutdown = asyncio.Event()
    install_signal_handlers(loop, shutdown)
    assert not shutdown.is_set()


# ----------------------------------------------------------------------
# SessionContext shape -- regression guard for renames.


def test_session_context_session_t_property_advances(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    t1 = ctx.session_t
    time.sleep(0.01)
    t2 = ctx.session_t
    assert t2 >= t1


def test_session_context_records_serialisable(tmp_path: Path) -> None:
    """A finalized record must round-trip through JSON without loss --
    this is what the downstream dashboard / ALPR pipelines read off
    disk."""
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    finalize_track(ctx, _moving_track())
    [record] = ctx.records
    assert isinstance(record, TrackRecord)
    payload = record.to_json_dict()
    roundtrip = TrackRecord.from_json_dict(payload)
    assert roundtrip.track_id == record.track_id
    assert roundtrip.color == record.color


# ----------------------------------------------------------------------
# Blur-skip observability + snap_stats in SessionMeta. Both surfaced
# in PR #16 after the live cutover found that fast-moving vehicles
# were getting fewer-than-expected 4K captures: blur skips were
# silently dropped (the runtime had no visibility), and there was no
# fire-latency data in the session JSON to calibrate trigger placement.


def _make_stub_snapshotter() -> Any:
    """Lightweight snapshotter stand-in.

    The runtime's snap walk only needs ``ctx.snapshotter is not None``
    plus ``.stats`` for the meta payload. Blur-gate decisions never
    reach ``.submit()`` so we don't have to model HTTP at all.
    """

    class _StubSnapshotter:
        def __init__(self) -> None:
            self.stats = SnapshotStats()

        def submit(self, _path: Path) -> Any:  # pragma: no cover - never called
            return None

    return _StubSnapshotter()


# A car before and past the one trigger of ``_blur_gated_ctx``, large enough
# to clear the 5% area gate (200*150 / (640*360) = 13%).
_BEFORE_THE_TRIGGER = Detection(20.0, 180.0, 220.0, 330.0, 0.9, 2, track_id=42)
_PAST_THE_TRIGGER = Detection(420.0, 180.0, 620.0, 330.0, 0.9, 2, track_id=42)


def _blur_gated_ctx(tmp_path: Path) -> SessionContext:
    """A context with one trigger halfway along the road and a blur gate
    that no test frame passes."""
    ctx = _build_ctx(tmp_path)
    # Frozen dataclass -- use replace.
    ctx.config = dataclasses.replace(
        ctx.config,
        snapshot=dataclasses.replace(ctx.config.snapshot, min_sharpness=1000.0),
    )
    ctx.snapshotter = _make_stub_snapshotter()
    ctx.frame_w, ctx.frame_h = _FRAME_W, _FRAME_H
    # Pre-init the planner so the lazy init in process_frame doesn't fire on
    # the first frame.
    ctx.planner = SnapPlanner(
        frame_width=_FRAME_W,
        frame_height=_FRAME_H,
        config=SnapPlannerConfig(
            min_sharpness=1000.0,
            road_gate=RoadGateConfig(
                polygon_frac=[(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)],
                trigger_t_prime=[0.5],
            ),
        ),
    )
    return ctx


async def test_process_frame_increments_blur_skip_counter_when_gate_trips(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A frame with sharpness below ``min_sharpness`` must:
    * advance ctx.blur_skip_count by one,
    * NOT call snapshotter.submit (the planner's decision short-circuits
      before the fire path),
    * emit one log line with the track id + sharpness + threshold."""
    ctx = _blur_gated_ctx(tmp_path)
    # Uniform grey frame -> sharpness 0 -> blur gate trips.
    frame = _frame(value=128)

    with caplog.at_level(logging.INFO, logger="streettracker.device.runtime"):
        for i, det in enumerate([_BEFORE_THE_TRIGGER, _PAST_THE_TRIGGER]):
            ctx.yolo = _StubYolo(returns=[det])
            await process_frame(ctx, QueuedFrame(i, i * 0.05, frame))

    assert ctx.blur_skip_count == 1
    assert any("blur skip" in r.message and "42" in r.message for r in caplog.records), [
        r.message for r in caplog.records
    ]


async def test_blur_skip_log_throttled_per_track(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A fast vehicle stays blurred for its whole visible span -- ten
    consecutive blurred frames should yield one log line, not ten. The
    counter still bumps every frame so the session total remains
    accurate."""
    ctx = _blur_gated_ctx(tmp_path)
    frame = _frame(value=128)

    with caplog.at_level(logging.INFO, logger="streettracker.device.runtime"):
        for i, det in enumerate([_BEFORE_THE_TRIGGER] + [_PAST_THE_TRIGGER] * 10):
            ctx.yolo = _StubYolo(returns=[det])
            await process_frame(ctx, QueuedFrame(i, i * 0.05, frame))

    blur_logs = [r for r in caplog.records if "blur skip" in r.message]
    assert len(blur_logs) == 1, f"expected 1 throttled log, got {len(blur_logs)}"
    assert ctx.blur_skip_count == 10


# ----------------------------------------------------------------------
# Completion-time bbox capture (Step 16 follow-through).


def test_fire_snap_records_completion_time_bbox(tmp_path: Path) -> None:
    """The snap ``_on_done`` callback must re-capture the track's
    CURRENT bbox when the HTTP snap lands. The 4K image is exposed
    ~0.7-1.3s after the fire decision (Step 16: 96 % of R->L read
    failures were the car exiting its fire-time bbox in that gap), so
    the completion-time bbox is where the car actually is in the saved
    file. The fire-time bbox stays untouched alongside it."""

    class _StubTask:
        def __init__(self) -> None:
            self._callbacks: list[Any] = []

        def add_done_callback(self, cb: Any) -> None:
            self._callbacks.append(cb)

        def result(self) -> bool:
            return True

        def fire_done(self) -> None:
            for cb in self._callbacks:
                cb(self)

    class _StubSnapshotter:
        def __init__(self) -> None:
            self.task = _StubTask()

        def submit(self, _path: Path) -> _StubTask:
            return self.task

    ctx = _build_ctx(tmp_path)
    snapper = _StubSnapshotter()
    ctx.snapshotter = cast("Any", snapper)
    tr = _moving_track_with_id(13, class_id=2)

    _fire_snap(ctx, tr, snap_index=2)
    assert tr.snap_fire_bboxes[2] == (450, 150, 550, 250)
    assert tr.snap_done_bboxes == {}  # nothing recorded until the snap lands

    # The car keeps moving while the HTTP snap is in flight.
    tr.points.append(
        MotionPoint(
            frame_idx=3,
            t=3.0,
            cx=700.0,
            cy=200.0,
            x1=650,
            y1=150,
            x2=750,
            y2=250,
            score=0.9,
        )
    )
    snapper.task.fire_done()

    assert tr.snap_done_bboxes[2] == (650, 150, 750, 250)
    assert tr.snap_fire_bboxes[2] == (450, 150, 550, 250)  # untouched
    assert 2 in tr.snap_saved_indexes


def test_fire_snap_records_fire_and_done_wall_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_fire_snap`` stamps the fire decision's wall time; the completion
    callback stamps when the JPEG landed. A failed snap gets no done time."""

    class _StubTask:
        def __init__(self, ok: bool) -> None:
            self.ok = ok
            self._callbacks: list[Any] = []

        def add_done_callback(self, cb: Any) -> None:
            self._callbacks.append(cb)

        def result(self) -> bool:
            return self.ok

        def fire_done(self) -> None:
            for cb in self._callbacks:
                cb(self)

    class _StubSnapshotter:
        def __init__(self) -> None:
            self.tasks: list[_StubTask] = []

        def submit(self, _path: Path) -> _StubTask:
            self.tasks.append(_StubTask(ok=len(self.tasks) == 0))  # 1st ok, 2nd fails
            return self.tasks[-1]

    clock = iter([1000.0, 1000.4, 1000.75])
    monkeypatch.setattr(time, "time", lambda: next(clock))
    ctx = _build_ctx(tmp_path)
    snapper = _StubSnapshotter()
    ctx.snapshotter = cast("Any", snapper)
    tr = _moving_track_with_id(15, class_id=2)

    _fire_snap(ctx, tr, snap_index=1)  # fire @ 1000.0
    _fire_snap(ctx, tr, snap_index=2)  # fire @ 1000.4
    snapper.tasks[0].fire_done()  # lands @ 1000.75
    snapper.tasks[1].fire_done()  # failed: no clock read

    assert tr.snap_fire_unix == {1: 1000.0, 2: 1000.4}
    assert tr.snap_done_unix == {1: 1000.75}


def test_fire_snap_failed_task_records_no_done_bbox(tmp_path: Path) -> None:
    """A snap whose HTTP task failed must not record a completion bbox
    (and the saved-index set stays empty -- nothing landed on disk)."""

    class _StubTask:
        def __init__(self) -> None:
            self._callbacks: list[Any] = []

        def add_done_callback(self, cb: Any) -> None:
            self._callbacks.append(cb)

        def result(self) -> bool:
            return False

        def fire_done(self) -> None:
            for cb in self._callbacks:
                cb(self)

    class _StubSnapshotter:
        def __init__(self) -> None:
            self.task = _StubTask()

        def submit(self, _path: Path) -> _StubTask:
            return self.task

    ctx = _build_ctx(tmp_path)
    snapper = _StubSnapshotter()
    ctx.snapshotter = cast("Any", snapper)
    tr = _moving_track_with_id(14, class_id=2)

    _fire_snap(ctx, tr, snap_index=1)
    snapper.task.fire_done()

    assert tr.snap_done_bboxes == {}
    assert tr.snap_saved_indexes == set()


def test_build_session_meta_includes_snap_stats_when_snapshotter_present(
    tmp_path: Path,
) -> None:
    ctx = _build_ctx(tmp_path)
    stats = SnapshotStats(
        attempts=5,
        successes=4,
        failures=1,
        dropped=0,
        latencies_ms=[100.0, 200.0, 300.0, 400.0],
    )

    class _SS:
        pass

    ss = _SS()
    ss.stats = stats  # type: ignore[attr-defined]
    ctx.snapshotter = ss  # type: ignore[assignment]
    ctx.blur_skip_count = 12

    meta = build_session_meta(ctx)
    assert meta.snap_stats is not None
    assert meta.snap_stats["attempts"] == 5
    assert meta.snap_stats["successes"] == 4
    assert meta.snap_stats["failures"] == 1
    assert meta.snap_stats["blur_skipped_frames"] == 12
    latency = meta.snap_stats["latency"]
    assert latency["count"] == 4
    assert latency["min_ms"] == 100.0
    assert latency["max_ms"] == 400.0


def test_build_session_meta_snap_stats_none_when_no_snapshotter(tmp_path: Path) -> None:
    """Batch mode + ``snapshot.enabled=False`` paths leave
    ``ctx.snapshotter`` as ``None``; ``snap_stats`` must then be ``None``
    rather than an empty dict so downstream consumers can short-circuit
    on missing data."""
    ctx = _build_ctx(tmp_path)
    assert ctx.snapshotter is None
    meta = build_session_meta(ctx)
    assert meta.snap_stats is None


def test_build_session_meta_emits_pipeline_counters_when_snapshotter_present(
    tmp_path: Path,
) -> None:
    """Pipeline aggregate counters are always emitted (even as zeros)
    when a snapshotter is present. Lets soak comparisons across configs
    diff against a stable key set."""
    ctx = _build_ctx(tmp_path)
    stats = SnapshotStats(attempts=2, successes=2, latencies_ms=[100.0, 200.0])

    class _SS:
        pass

    ss = _SS()
    ss.stats = stats  # type: ignore[attr-defined]
    ctx.snapshotter = ss  # type: ignore[assignment]
    ctx.pipeline_fires_total = 7
    ctx.pipeline_throttled = 23
    ctx.pipeline_budget_exhausted = 4

    meta = build_session_meta(ctx)
    assert meta.snap_stats is not None
    assert meta.snap_stats["pipeline_fires"] == 7
    assert meta.snap_stats["pipeline_throttled"] == 23
    assert meta.snap_stats["pipeline_budget_exhausted"] == 4
    # Per-track distributions only land when we actually have finalized
    # tracks with pipeline state -- this ctx has none.
    assert "fires_per_track" not in meta.snap_stats
    assert "time_in_band_ms_per_track" not in meta.snap_stats


def test_build_session_meta_includes_per_track_distributions_when_populated(
    tmp_path: Path,
) -> None:
    """When the per_track_* lists carry finalized-track samples,
    snap_stats must include p50 / p90 / max / mean / n summaries that
    the operator can read post-soak to tune pipeline_interval_ms."""
    ctx = _build_ctx(tmp_path)
    stats = SnapshotStats(attempts=1, successes=1, latencies_ms=[100.0])

    class _SS:
        pass

    ss = _SS()
    ss.stats = stats  # type: ignore[attr-defined]
    ctx.snapshotter = ss  # type: ignore[assignment]
    # 5 tracks, fires ranging 0..6; time-in-band 0..10s.
    ctx.per_track_fires_total = [0, 1, 3, 5, 6]
    ctx.per_track_time_in_band_ms = [0.0, 1500.0, 4000.0, 8000.0, 10000.0]

    meta = build_session_meta(ctx)
    assert meta.snap_stats is not None
    fpt = meta.snap_stats["fires_per_track"]
    assert fpt["n"] == 5
    assert fpt["zero"] == 1
    assert fpt["max"] == 6
    # Nearest-rank p50 of 5 sorted values -> index int(5*0.5)=2 -> value 3.
    assert fpt["p50"] == 3
    tib = meta.snap_stats["time_in_band_ms_per_track"]
    assert tib["n"] == 5
    assert tib["max_ms"] == 10000.0


def test_session_meta_round_trips_snap_stats_through_json(tmp_path: Path) -> None:
    """The schema contract: meta.json -> SessionMeta -> meta.json must
    preserve snap_stats verbatim. Guards against an accidental field
    drop in to_json_dict / from_json_dict."""
    ctx = _build_ctx(tmp_path)
    stats = SnapshotStats(attempts=1, successes=1, latencies_ms=[50.0])

    class _SS:
        pass

    ss = _SS()
    ss.stats = stats  # type: ignore[attr-defined]
    ctx.snapshotter = ss  # type: ignore[assignment]
    ctx.blur_skip_count = 3
    meta = build_session_meta(ctx)
    payload = meta.to_json_dict()
    assert "snap_stats" in payload
    from streettracker.common.schema import SessionMeta

    roundtrip = SessionMeta.from_json_dict(payload)
    assert roundtrip.snap_stats == meta.snap_stats


# ----------------------------------------------------------------------
# run_session disable kwargs -- used by `streettracker batch` to skip
# the live-only subsystems (Reolink snapshotter, dashboard).


async def test_run_session_skips_snapshotter_when_disabled(tmp_path: Path) -> None:
    """``enable_snapshotter=False`` must skip the Reolink HTTP client
    and the snap-cleanup task even when the config has them enabled.
    Exercises run_session end-to-end against an immediately-EOF file
    source so we never need a real Ultralytics engine."""
    from streettracker.device.runtime import run_session

    class _ImmediateEOF:
        is_file = True
        fps = 30.0
        opens = 0
        closes = 0

        def open(self) -> None:
            self.opens += 1

        def frames(self):  # type: ignore[no-untyped-def]
            return
            yield  # makes this a generator

        def close(self) -> None:
            self.closes += 1

    cfg = _load_example_config()
    out_root = tmp_path / "out"
    rc = await run_session(
        cfg,
        _ImmediateEOF(),
        output_root=out_root,
        no_html=True,
        no_json=True,
        yolo=_StubYolo(),
        ir_detector=IRDetector(),
        enable_snapshotter=False,
        enable_dashboard=False,
        shutdown_grace_s=2.0,
    )
    assert rc == 0
    # The session directory was created -- run_session always lays it down.
    sessions = list(out_root.iterdir())
    assert len(sessions) == 1


async def test_run_session_disables_dashboard_when_disabled(tmp_path: Path) -> None:
    """``enable_dashboard=False`` must skip the aiohttp bind even when
    the config has it enabled. Without this, batch runs would
    needlessly grab port 8080 on the dev box."""
    import socket

    from streettracker.device.runtime import run_session

    # Pre-bind port 8080 (config default) so that *if* the dashboard
    # mistakenly tried to bind it would either succeed on a different
    # port or fail noisily -- either way we'd notice. With the kwarg
    # honoured, the bind is never attempted.
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)

    class _ImmediateEOF:
        is_file = True
        fps = 30.0

        def open(self) -> None:
            pass

        def frames(self):  # type: ignore[no-untyped-def]
            return
            yield

        def close(self) -> None:
            pass

    try:
        cfg = _load_example_config()
        rc = await run_session(
            cfg,
            _ImmediateEOF(),
            output_root=tmp_path / "out",
            no_html=True,
            no_json=True,
            yolo=_StubYolo(),
            ir_detector=IRDetector(),
            enable_snapshotter=False,
            enable_dashboard=False,
            shutdown_grace_s=2.0,
        )
        assert rc == 0
    finally:
        holder.close()


# ----------------------------------------------------------------------
# Summary page regeneration must not hold up frame processing.
#
# Until 2026-11 the page was regenerated inline in process_frame, converting
# every record held: 0.5 s + 0.24 ms per record on the Orin, with no frame
# processed meanwhile (.claude/loop_stall_check.py).


def _idle_ctx(tmp_path: Path, n_tracks: int = 1) -> SessionContext:
    """A context with kept tracks and the idle timer already run out."""
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    for i in range(n_tracks):
        finalize_track(ctx, _moving_track_with_id(100 + i, class_id=2))
    ctx.last_finalize_mono = time.monotonic() - 60.0
    return ctx


class _BlockedWrite:
    """Stands in for write_summary: blocks until released, then really writes."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.calls = 0
        self._real = runtime_mod.write_summary

    def __call__(self, snapshot: Any, output_dir: Path, html_path: Path) -> None:
        self.calls += 1
        assert self.release.wait(10.0), "test never released the page write"
        self._real(snapshot, output_dir, html_path)


def _row_ids(ctx: SessionContext) -> list[int]:
    rows = json.loads((ctx.output_dir / "vehicles.json").read_text(encoding="utf-8"))
    return [r["track_id"] for r in rows]


def test_finalize_track_adds_one_summary_row_per_kept_track(tmp_path: Path) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    finalize_track(ctx, _moving_track())
    assert len(ctx.summary_rows) == len(ctx.records) == 1
    # A dropped track adds no row.
    short = BufferedTrack(id=1, class_id=2)
    short.points.append(
        MotionPoint(frame_idx=0, t=0.0, cx=100, cy=100, x1=80, y1=80, x2=120, y2=120, score=0.9)
    )
    finalize_track(ctx, short)
    assert len(ctx.summary_rows) == len(ctx.records) == 1


async def test_idle_regen_does_not_wait_for_the_page_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _idle_ctx(tmp_path)
    blocked = _BlockedWrite()
    monkeypatch.setattr(runtime_mod, "write_summary", blocked)
    html_path = session_paths(tmp_path, "session_test")["summary_html"]
    try:
        await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))
        # The frame is finished although the page write is still blocked.
        task = ctx.html_write_task
        assert task is not None and not task.done()
        assert ctx.html_dirty is False
        assert ctx.html_writes == 0

        # Frames keep being processed while it is blocked...
        for i in range(1, 6):
            await process_frame(ctx, QueuedFrame(i, float(i), _frame()))
        assert ctx.frames_processed == 6
        assert ctx.frames_inferred == 6
        assert not html_path.exists()

        # ...and a track finalised meanwhile does not start a second write on
        # top of the first; the page just stays dirty.
        finalize_track(ctx, _moving_track_with_id(200, class_id=2))
        ctx.last_finalize_mono = time.monotonic() - 60.0
        await process_frame(ctx, QueuedFrame(6, 6.0, _frame()))
        assert ctx.html_write_task is task
        assert ctx.html_dirty is True
    finally:
        blocked.release.set()
    await task
    await asyncio.sleep(0)
    assert blocked.calls == 1
    assert ctx.html_writes == 1
    assert _row_ids(ctx) == [100]

    # Once the first write has landed, the next idle frame writes the rest.
    await process_frame(ctx, QueuedFrame(7, 7.0, _frame()))
    second = ctx.html_write_task
    assert second is not None and second is not task
    await second
    await asyncio.sleep(0)
    assert ctx.html_writes == 2
    assert ctx.html_dirty is False
    assert _row_ids(ctx) == [100, 200]
    assert html_path.exists()


async def test_regeneration_does_no_per_record_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _idle_ctx(tmp_path, n_tracks=25)

    def must_not_run(record: Any) -> dict[str, Any]:
        raise AssertionError("a record was converted again during a regeneration")

    # Rows were serialised at finalise. Regenerating the page must not go back
    # to the records, or its cost grows with the session again.
    monkeypatch.setattr(summary_mod, "summary_row", must_not_run)
    for _ in range(3):
        ctx.html_dirty = True
        assert start_html_write(ctx) is True
        task = ctx.html_write_task
        assert task is not None
        await task
        await asyncio.sleep(0)
    assert ctx.html_writes == 3
    assert len(_row_ids(ctx)) == 25


async def test_failed_page_write_is_logged_and_not_retried_every_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _idle_ctx(tmp_path)
    calls = {"n": 0}

    def failing(snapshot: Any, output_dir: Path, html_path: Path) -> None:
        calls["n"] += 1
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(runtime_mod, "write_summary", failing)
    with caplog.at_level(logging.WARNING, logger="streettracker.device.runtime"):
        await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))
        task = ctx.html_write_task
        assert task is not None
        await asyncio.wait([task])
        await asyncio.sleep(0)
        for i in range(1, 4):
            await process_frame(ctx, QueuedFrame(i, float(i), _frame()))
    assert calls["n"] == 1
    assert ctx.html_writes == 0
    assert any("summary page write failed" in r.getMessage() for r in caplog.records)


async def test_settle_html_write_waits_for_the_write_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _idle_ctx(tmp_path)
    await settle_html_write(ctx)  # nothing in flight: returns at once

    blocked = _BlockedWrite()
    monkeypatch.setattr(runtime_mod, "write_summary", blocked)
    assert start_html_write(ctx) is True
    task = ctx.html_write_task
    assert task is not None and not task.done()
    asyncio.get_running_loop().call_later(0.05, blocked.release.set)
    await settle_html_write(ctx)
    assert task.done()
    await asyncio.sleep(0)
    assert ctx.html_writes == 1


async def test_settle_html_write_gives_up_after_its_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _idle_ctx(tmp_path)
    blocked = _BlockedWrite()
    monkeypatch.setattr(runtime_mod, "write_summary", blocked)
    start_html_write(ctx)
    task = ctx.html_write_task
    assert task is not None
    try:
        await settle_html_write(ctx, timeout_s=0.05)  # shutdown must not hang on a stuck disk
        assert not task.done()
    finally:
        blocked.release.set()
    await task


def test_write_html_covers_records_added_behind_its_back(
    tmp_path: Path, sample_track: TrackRecord
) -> None:
    # Tests (and anything else) may put records straight into ctx.records.
    # The page must still show them.
    ctx = _build_ctx(tmp_path)
    ctx.records.append(sample_track)
    assert len(ctx.summary_rows) == 0
    write_html(ctx)
    assert len(ctx.summary_rows) == 1
    assert ctx.html_writes == 1
    assert _row_ids(ctx) == [42]


# ----------------------------------------------------------------------
# Building the planner from the settings, on the first frame.


def _built_planner(tmp_path: Path, **snapshot: Any) -> SnapPlanner:
    """The planner the runtime builds from the example config, with these
    ``snapshot`` settings changed."""
    ctx = _build_ctx(tmp_path)
    ctx.config = dataclasses.replace(
        ctx.config, snapshot=dataclasses.replace(ctx.config.snapshot, **snapshot)
    )
    ctx.snapshotter = _make_stub_snapshotter()
    ctx.frame_w, ctx.frame_h = _FRAME_W, _FRAME_H
    _maybe_lazy_init_planner(ctx)
    assert ctx.planner is not None
    return ctx.planner


def test_the_planner_gets_the_configs_snap_settings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    gate = _load_example_config().snapshot.snap_gate
    assert gate is not None
    gate = dataclasses.replace(
        gate,
        pipeline_interval_ms=400,
        pipeline_max_per_track=15,
        pipeline_t_usable_by_direction={"forward": [0.1, 0.2], "reverse": [0.3, 0.6]},
    )
    with caplog.at_level(logging.INFO, logger="streettracker.device.runtime"):
        planner = _built_planner(
            tmp_path,
            area_threshold_frac=0.02,
            min_sharpness=77.0,
            post_fire_cooldown_frames=7,
            snap_gate=gate,
        )

    cfg = planner.config
    assert (cfg.area_threshold_frac, cfg.min_sharpness, cfg.post_fire_cooldown_frames) == (
        0.02,
        77.0,
        7,
    )
    assert cfg.road_gate is not None
    assert (cfg.road_gate.pipeline_interval_ms, cfg.road_gate.pipeline_max_per_track) == (400, 15)
    road = planner.road_gate
    assert road is not None
    assert road.triggers_t_prime == gate.trigger_t_prime
    assert road.trigger_directions == gate.trigger_directions
    assert (road.t_usable_lo, road.t_usable_hi) == gate.t_usable_frac
    assert (road.pipeline_band_forward, road.pipeline_band_reverse) == ((0.1, 0.2), (0.3, 0.6))
    assert [r.levelno for r in caplog.records] == [logging.INFO]
    assert "mode=road_gate" in caplog.text


def test_a_config_without_a_snap_gate_is_warned_about(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Such a session banks no 4K snap of any car, so the log has to say so."""
    with caplog.at_level(logging.WARNING, logger="streettracker.device.runtime"):
        planner = _built_planner(tmp_path, snap_gate=None)
    assert planner.road_gate is None
    assert "no snapshot.snap_gate" in caplog.text


# ----------------------------------------------------------------------
# Snap planning: each track is measured once per frame, and the three
# decision passes (trigger, pipeline, door) run whole, in that order.


class _RecordingPlanner:
    """Stands in for SnapPlanner: records every decision it is asked for and
    fires where the test says to. ``fire`` maps (pass, track id) to the snap
    index to fire with."""

    road_gate = None

    def __init__(self, fire: dict[tuple[str, int], int] | None = None) -> None:
        self.fire = fire or {}
        self.calls: list[tuple[str, int, float | None]] = []

    def _decide(self, kind: str, track_id: int, sharpness: float | None) -> SnapDecision:
        self.calls.append((kind, track_id, sharpness))
        index = self.fire.get((kind, track_id))
        if index is None:
            return SnapDecision(False, "tracking", 0.0)
        return SnapDecision(True, "trigger_crossing", 1.0, index)

    def consider(self, *, track_id: int, sharpness: float | None = None, **_: Any) -> SnapDecision:
        return self._decide("trigger", track_id, sharpness)

    def consider_pipeline(
        self, *, track_id: int, sharpness: float | None = None, **_: Any
    ) -> SnapDecision:
        return self._decide("pipeline", track_id, sharpness)

    def consider_door(self, *, track_id: int, **_: Any) -> SnapDecision:
        return self._decide("door", track_id, None)

    def forget(self, track_id: int) -> None:
        pass


class _CappedSnapshotter:
    """Refuses a submit once ``cap`` snaps are in flight, as the real one
    does. Nothing ever lands, so every accepted snap stays in flight."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.stats = SnapshotStats()
        self.accepted: list[str] = []
        self.refused: list[str] = []

    def submit(self, path: Path) -> Any:
        if len(self.accepted) >= self.cap:
            self.refused.append(path.name)
            return None
        self.accepted.append(path.name)

        class _InFlight:
            def add_done_callback(self, _cb: Any) -> None:
                pass

        return _InFlight()


_TWO_CARS = [
    Detection(100.0, 100.0, 200.0, 200.0, 0.9, 2, track_id=1),
    Detection(300.0, 100.0, 400.0, 200.0, 0.9, 2, track_id=2),
]
_DOOR_ZONE = DoorZone(polygon_frac=[[0.76, 0.0], [1.0, 0.0], [1.0, 1.0], [0.76, 1.0]])


def _planning_ctx(
    tmp_path: Path, planner: _RecordingPlanner, *, min_sharpness: float, cap: int = 4
) -> SessionContext:
    ctx = _build_ctx(tmp_path)
    ctx.config = dataclasses.replace(
        ctx.config,
        snapshot=dataclasses.replace(ctx.config.snapshot, min_sharpness=min_sharpness),
    )
    ctx.frame_w, ctx.frame_h = _FRAME_W, _FRAME_H
    ctx.planner = cast("Any", planner)
    ctx.snapshotter = cast("Any", _CappedSnapshotter(cap))
    ctx.door_zone = _DOOR_ZONE
    ctx.yolo = _StubYolo(returns=list(_TWO_CARS))
    return ctx


async def test_each_track_is_measured_once_per_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trigger and pipeline decisions used to measure the same box on the
    same frame separately. Now one measurement per track serves both."""
    planner = _RecordingPlanner()
    ctx = _planning_ctx(tmp_path, planner, min_sharpness=50.0)
    measured: list[tuple[float, float, float, float]] = []

    def counting(_frame: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
        measured.append(bbox)
        return 100.0 * len(measured)  # a different value on every call

    monkeypatch.setattr(runtime_mod, "_bbox_center_sharpness", counting)
    await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))

    assert measured == [(100.0, 100.0, 200.0, 200.0), (300.0, 100.0, 400.0, 200.0)]
    # Whole passes in a fixed order, both blur-gated passes seeing the one
    # measurement; the door pass has no blur gate.
    assert planner.calls == [
        ("trigger", 1, 100.0),
        ("trigger", 2, 200.0),
        ("pipeline", 1, 100.0),
        ("pipeline", 2, 200.0),
        ("door", 1, None),
        ("door", 2, None),
    ]


async def test_no_sharpness_is_measured_with_the_blur_gate_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = _RecordingPlanner()
    ctx = _planning_ctx(tmp_path, planner, min_sharpness=0.0)

    def must_not_run(_frame: np.ndarray, _bbox: Any) -> float:
        raise AssertionError("sharpness was measured although min_sharpness is 0")

    monkeypatch.setattr(runtime_mod, "_bbox_center_sharpness", must_not_run)
    await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))
    assert [c[2] for c in planner.calls] == [None] * 6


async def test_door_pass_only_runs_with_a_door_zone(tmp_path: Path) -> None:
    planner = _RecordingPlanner()
    ctx = _planning_ctx(tmp_path, planner, min_sharpness=0.0)
    ctx.door_zone = None
    await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))
    assert [c[0] for c in planner.calls] == ["trigger", "trigger", "pipeline", "pipeline"]


async def test_a_trigger_fire_is_not_dropped_for_another_tracks_pipeline_fire(
    tmp_path: Path,
) -> None:
    """With one snapshot slot free, the earlier track's pipeline fire and the
    later track's trigger crossing compete for it. The trigger must win: that
    is why the passes run whole instead of track by track."""
    planner = _RecordingPlanner(fire={("pipeline", 1): 1, ("trigger", 2): 1})
    ctx = _planning_ctx(tmp_path, planner, min_sharpness=0.0, cap=1)
    await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))

    snapshotter = cast("Any", ctx.snapshotter)
    assert snapshotter.accepted == ["vehicle_2_main_1.jpg"]
    assert snapshotter.refused == ["vehicle_1_main_1.jpg"]
    assert ctx.pipeline_fires_total == 1  # counted when decided, as before


class _InstantCamera:
    """A snapshotter whose pictures land at once, no two of them the same."""

    def __init__(self) -> None:
        self.stats = SnapshotStats()
        self.taken: list[str] = []

    def submit(self, path: Path) -> Any:
        self.taken.append(f"picture {len(self.taken) + 1}, taken as {path.name}")
        path.write_text(self.taken[-1], encoding="utf-8")

        class _Landed:
            def add_done_callback(self, callback: Any) -> None:
                callback(self)

            def result(self) -> bool:
                return True

        return _Landed()


class _SlowCamera:
    """A snapshotter whose pictures land when the test says so."""

    def __init__(self) -> None:
        self.stats = SnapshotStats()
        self.asked: list[str] = []
        self._on_the_way: list[tuple[Path, asyncio.Future[bool]]] = []

    def submit(self, path: Path) -> Any:
        self.asked.append(path.name)
        landing = asyncio.get_running_loop().create_future()
        self._on_the_way.append((path, landing))
        return landing

    async def land(self, *, ok: bool = True) -> None:
        """Everything on its way lands, or fails."""
        for path, landing in self._on_the_way:
            if ok:
                path.write_bytes(b"jpeg")
            landing.set_result(ok)
        self._on_the_way.clear()
        await asyncio.sleep(0)  # the callbacks run

    async def drain(self, *, timeout: float = 10.0) -> int:
        n = len(self._on_the_way)
        await self.land()
        return n


class _Street:
    """One road user moved along the street by the test, a frame every tenth
    of a second, with the real planner deciding on the snaps.

    The road is the lower left of the picture (x up to 448), with a trigger
    halfway (x = 224) and a pipeline snap every 0.35 s: between two frames, so
    that rounding can't decide it. The door is at the right edge (x > 486).
    """

    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, camera: Any, *, class_id: int = 2
    ) -> None:
        self.ctx = ctx = _build_ctx(tmp_path)
        ctx.is_file_source = True  # the frames carry the time
        ctx.door_zone = _DOOR_ZONE
        ctx.planner = SnapPlanner(
            _FRAME_W,
            _FRAME_H,
            SnapPlannerConfig(
                area_threshold_frac=0.0,
                road_gate=RoadGateConfig(
                    polygon_frac=[(0.0, 0.5), (0.7, 0.5), (0.7, 1.0), (0.0, 1.0)],
                    trigger_t_prime=[0.5],
                    pipeline_interval_ms=350,
                ),
            ),
            door_zone=_DOOR_ZONE,
        )
        ctx.snapshotter = camera
        self.yolo = ctx.yolo = _StubYolo()
        self.class_id = class_id
        self.frames = 0
        self.now = 0.0
        monkeypatch.setattr(
            runtime_mod,
            "time",
            SimpleNamespace(
                monotonic=lambda: 100.0 + self.now,
                time=lambda: _T0_WALL + self.now,
                perf_counter=time.perf_counter,
            ),
        )

    async def frame(
        self, x: float | None, *, class_id: int | None = None, score: float = 0.9
    ) -> None:
        """The next frame: the road user at ``x``, or out of sight."""
        self.now = self.frames * 0.1
        cls = self.class_id if class_id is None else class_id
        self.yolo.returns = (
            [] if x is None else [Detection(x - 20, 200.0, x + 20, 300.0, score, cls, track_id=5)]
        )
        await process_frame(self.ctx, QueuedFrame(self.frames, self.now, _colour_frame()))
        self.frames += 1

    async def out_of_sight(self, frames: int | None = None) -> None:
        """Long enough for the track to close, unless told otherwise."""
        for _ in range(self.ctx.buffer.max_misses + 1 if frames is None else frames):
            await self.frame(None)


async def test_no_snap_is_written_over_by_a_later_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Someone leaves the house and walks up the road, is out of sight for long
    enough that the track closes, and walks back to the door under the same id.
    Every picture taken is on disk at the end, listed by the track that took it."""
    camera = _InstantCamera()
    street = _Street(tmp_path, monkeypatch, camera, class_id=0)
    ctx = street.ctx
    up_the_road = [float(x) for x in range(580, 80, -20)]
    for x in [*[600.0] * 10, *up_the_road]:
        await street.frame(x)
    await street.out_of_sight()
    for x in up_the_road[::-1]:
        await street.frame(x)
    await street.out_of_sight()

    out, back = ctx.records
    assert (out.track_id, back.track_id) == (5, 5)
    assert out.main_snaps + back.main_snaps == list(range(1, len(camera.taken) + 1))
    on_disk = [
        (ctx.output_dir / f"person_5_main_{n}.jpg").read_text(encoding="utf-8")
        for n in out.main_snaps + back.main_snaps
    ]
    assert on_disk == camera.taken
    # Both tracks took door and road pictures, or this would prove little.
    assert min(len(out.main_snaps), len(back.main_snaps)) >= 5
    assert ctx.door_fires_total >= 5 and ctx.pipeline_fires_total >= 8


# A track the detector has lost stays open for ``max_misses`` frames. Until
# 2026-12-27 it went on asking for 4K snaps in that time, as if it were still
# there, and the last of them landed after its record had been written.


async def test_only_a_track_seen_on_the_frame_is_considered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner = _RecordingPlanner()
    ctx = _planning_ctx(tmp_path, planner, min_sharpness=50.0)
    measured: list[Any] = []
    monkeypatch.setattr(
        runtime_mod, "_bbox_center_sharpness", lambda _frame, bbox: measured.append(bbox) or 100.0
    )
    await process_frame(ctx, QueuedFrame(0, 0.0, _frame()))
    planner.calls.clear()
    measured.clear()

    cast("Any", ctx.yolo).returns = _TWO_CARS[1:]  # the first car is lost
    await process_frame(ctx, QueuedFrame(1, 0.1, _frame()))

    assert [tr.id for tr in ctx.buffer.active()] == [1, 2]  # still open
    assert [c[:2] for c in planner.calls] == [("trigger", 2), ("pipeline", 2), ("door", 2)]
    assert measured == [(300.0, 100.0, 400.0, 200.0)]


@pytest.mark.parametrize(
    ("class_id", "path"),
    [(2, range(240, 460, 20)), (0, range(580, 480, -9))],
    ids=["a car on the road", "someone at the door"],
)
async def test_a_track_out_of_sight_asks_for_no_pictures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, class_id: int, path: range
) -> None:
    """It is last seen where pictures are taken, so the clock alone would have
    asked for more of them."""
    camera = _InstantCamera()
    street = _Street(tmp_path, monkeypatch, camera, class_id=class_id)
    for x in path:
        await street.frame(float(x))
    taken_in_view = len(camera.taken)
    assert taken_in_view >= 2

    await street.out_of_sight()

    assert len(camera.taken) == taken_in_view
    [record] = street.ctx.records
    assert record.main_snaps == list(range(1, taken_in_view + 1))


async def test_a_track_lost_for_a_moment_is_photographed_once_seen_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    camera = _InstantCamera()
    street = _Street(tmp_path, monkeypatch, camera)
    await street.frame(240.0)
    await street.frame(260.0)
    assert len(camera.taken) == 1
    await street.out_of_sight(frames=6)  # past the 0.35 s, so one is due
    assert len(camera.taken) == 1
    await street.frame(400.0)
    assert len(camera.taken) == 2
    assert len(street.ctx.buffer.active()) == 1  # one and the same track


async def test_a_track_waits_for_its_last_picture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The camera sometimes takes longer than a lost track stays open. The
    picture was then on disk but in no record, and nothing downstream knew
    where in it to look."""
    camera = _SlowCamera()
    street = _Street(tmp_path, monkeypatch, camera)
    ctx = street.ctx
    for x in range(200, 440, 20):
        await street.frame(float(x))
    await camera.land()
    await street.frame(440.0)  # 1.2 s in, when another one is due
    assert ctx.buffer.active()[0].snaps_in_flight == 1

    await street.out_of_sight(frames=ctx.buffer.max_misses + 8)
    assert ctx.records == []
    await camera.land()
    landed = _T0_WALL + street.now
    await street.frame(None)

    [record] = ctx.records
    assert record.main_snaps == list(range(1, len(camera.asked) + 1))
    assert record.main_snap_done_unix is not None and record.main_snap_bboxes_done is not None
    assert record.main_snap_done_unix[-1] == pytest.approx(landed)
    assert record.main_snap_bboxes_done[-1] == [420, 200, 460, 300]  # where it was last seen
    assert ctx.buffer.active() == []


async def test_a_track_seen_again_while_it_waits_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tracker remembers a lost id for longer than the runtime does. The
    id that comes back is the same car, and its track is still there."""
    camera = _SlowCamera()
    street = _Street(tmp_path, monkeypatch, camera)
    for x in range(240, 360, 20):
        await street.frame(float(x))
    await street.out_of_sight(frames=street.ctx.buffer.max_misses + 5)
    for x in range(360, 460, 20):
        await street.frame(float(x))
    await camera.land()
    await street.out_of_sight()

    [record] = street.ctx.records
    assert record.num_detections == 11
    assert record.main_snaps == list(range(1, len(camera.asked) + 1))


async def test_a_track_does_not_wait_for_a_picture_that_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    camera = _SlowCamera()
    street = _Street(tmp_path, monkeypatch, camera)
    for x in range(240, 460, 20):
        await street.frame(float(x))
    await camera.land(ok=False)
    await street.out_of_sight()

    [record] = street.ctx.records
    assert record.main_snaps == [] and len(camera.asked) >= 2


async def test_a_picture_that_lands_late_gets_its_tracks_final_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked for while the track still looked like a person, it lands long
    after the track turned out to be a car and went out of sight."""
    camera = _SlowCamera()
    street = _Street(tmp_path, monkeypatch, camera)
    await street.frame(240.0, class_id=0, score=0.3)
    assert camera.asked == ["person_5_main_1.jpg"]
    for x in range(260, 460, 20):
        await street.frame(float(x))
    await street.out_of_sight(frames=street.ctx.buffer.max_misses + 5)
    await camera.land()
    await street.frame(None)

    [record] = street.ctx.records
    assert record.asset_prefix == "vehicle"
    assert sorted(p.name for p in street.ctx.output_dir.glob("*_main_*.jpg")) == [
        f"vehicle_5_main_{n}.jpg" for n in record.main_snaps
    ]
    assert record.main_snaps[0] == 1


async def test_a_change_to_infrared_waits_for_the_last_pictures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No frame is inferred in infrared, so the tracks are cut off there and
    then: with their last pictures, not without."""
    camera = _SlowCamera()
    street = _Street(tmp_path, monkeypatch, camera)
    ctx = street.ctx
    for x in range(240, 460, 20):
        await street.frame(float(x))
    assert ctx.buffer.active()[0].snaps_in_flight >= 2

    grey = _frame(80)
    while not ctx.ir.in_ir_mode:
        street.yolo.returns = [Detection(420.0, 200.0, 460.0, 300.0, 0.9, 2, track_id=5)]
        await process_frame(ctx, QueuedFrame(street.frames, street.now, grey))
        street.frames += 1

    [record] = ctx.records
    assert record.main_snaps == list(range(1, len(camera.asked) + 1))


# ----------------------------------------------------------------------
# Shutdown drain. It runs on the event loop, where the callbacks of snaps
# still landing update the same tracks. A worker thread (where the drain ran
# until 2026-11) could also outlive its time limit and go on adding records
# while the session's outputs were being written.


def _ctx_with_active_tracks(tmp_path: Path, track_ids: list[int]) -> SessionContext:
    """A context whose buffer holds moving tracks that finalise into records."""
    ctx = _build_ctx(tmp_path)
    ctx.frame_w, ctx.frame_h = _FRAME_W, _FRAME_H
    for i, x in enumerate([100.0, 300.0, 500.0]):
        dets = [Detection(x - 50, 150.0, x + 50, 250.0, 0.9, 2, track_id=tid) for tid in track_ids]
        ctx.buffer.ingest(dets, i, float(i), _frame())
    assert len(ctx.buffer.active()) == len(track_ids)
    return ctx


@contextlib.asynccontextmanager
async def _camera(answer: Any) -> AsyncIterator[ReolinkSnapshotter]:
    """The real snapshotter, with ``answer`` standing in for the camera."""
    app = web.Application()
    app.router.add_get("/snap", answer)
    async with TestServer(app) as server, aiohttp.ClientSession() as session:
        yield ReolinkSnapshotter(url=str(server.make_url("/snap")), session=session)


async def test_drain_finalises_on_the_event_loops_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _ctx_with_active_tracks(tmp_path, [7, 8])
    real = runtime_mod.finalize_track
    threads: list[int] = []

    def recording(c: SessionContext, tr: BufferedTrack) -> None:
        threads.append(threading.get_ident())
        real(c, tr)

    monkeypatch.setattr(runtime_mod, "finalize_track", recording)
    await _drain_active(ctx, grace_s=5.0)

    assert threads == [threading.get_ident()] * 2
    assert [r.track_id for r in ctx.records] == [7, 8]
    assert ctx.buffer.active() == []


async def test_drain_waits_for_the_last_pictures(tmp_path: Path) -> None:
    """The pictures asked for just before a stop are in the records too."""

    async def slow_camera(_request: web.Request) -> web.Response:
        await asyncio.sleep(0.2)
        return web.Response(body=b"\xff\xd8\xff" + bytes(200))

    ctx = _ctx_with_active_tracks(tmp_path, [7, 8])
    async with _camera(slow_camera) as ctx.snapshotter:
        for tr in ctx.buffer.active():
            _fire_snap(ctx, tr, 1)
        await _drain_active(ctx, grace_s=5.0)

    assert [(r.track_id, r.main_snaps) for r in ctx.records] == [(7, [1]), (8, [1])]
    assert (ctx.output_dir / "vehicle_7_main_1.jpg").exists()


async def test_drain_does_not_wait_for_ever_for_a_picture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera that has stopped answering may cost half the time there is, not
    the tracks."""
    stop = asyncio.Event()

    async def dead_camera(_request: web.Request) -> web.Response:
        await stop.wait()
        return web.Response(status=503)

    waits: list[float] = []
    real = ReolinkSnapshotter.drain

    async def cut_short(camera: ReolinkSnapshotter, *, timeout: float) -> int:
        waits.append(timeout)
        return await real(camera, timeout=0.05)

    monkeypatch.setattr(ReolinkSnapshotter, "drain", cut_short)
    ctx = _ctx_with_active_tracks(tmp_path, [7, 8])
    async with _camera(dead_camera) as ctx.snapshotter:
        _fire_snap(ctx, ctx.buffer.active()[0], 1)
        await _drain_active(ctx, grace_s=60.0)
        stop.set()

    assert waits == [30.0]
    assert [(r.track_id, r.main_snaps) for r in ctx.records] == [(7, []), (8, [])]


async def test_drain_survives_a_track_that_fails_to_finalise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    ctx = _ctx_with_active_tracks(tmp_path, [1, 2, 3])
    real = runtime_mod.finalize_track

    def failing_for_2(c: SessionContext, tr: BufferedTrack) -> None:
        if tr.id == 2:
            raise OSError(28, "No space left on device")
        real(c, tr)

    monkeypatch.setattr(runtime_mod, "finalize_track", failing_for_2)
    with caplog.at_level(logging.ERROR, logger="streettracker.device.runtime"):
        await _drain_active(ctx, grace_s=5.0)

    assert [r.track_id for r in ctx.records] == [1, 3]
    assert any("finalising track 2 at shutdown failed" in r.getMessage() for r in caplog.records)


async def test_drain_stops_at_its_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The drain must hand back in time for the outputs to be written before
    systemd's stop timeout: tracks it has not reached by then are dropped."""
    ctx = _ctx_with_active_tracks(tmp_path, [1, 2, 3])
    real = runtime_mod.finalize_track
    now = 1000.0  # the runtime's clock, which only a slow track moves on

    def slow(c: SessionContext, tr: BufferedTrack) -> None:
        nonlocal now
        now += 20.0
        real(c, tr)

    monkeypatch.setattr(runtime_mod, "finalize_track", slow)
    monkeypatch.setattr(runtime_mod, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))
    with caplog.at_level(logging.WARNING, logger="streettracker.device.runtime"):
        await _drain_active(ctx, grace_s=10.0)

    assert [r.track_id for r in ctx.records] == [1]
    assert any("2 of 3 tracks not finalised" in r.getMessage() for r in caplog.records)


def _colour_frame() -> np.ndarray:
    """A frame the IR detector reads as daylight."""
    frame = np.zeros((_FRAME_H, _FRAME_W, 3), dtype=np.uint8)
    frame[:, :, 1] = 128
    frame[:, :, 2] = 255
    return frame


async def _run_one_frame_session(tmp_path: Path) -> Path:
    """run_session over one frame that leaves track 5 active at end of file.
    Returns the session directory."""
    from streettracker.device.runtime import run_session

    source = _FakeSource([(0, 0.0, _colour_frame())])
    rc = await run_session(
        _load_example_config(),
        cast("Any", source),
        output_root=tmp_path / "out",
        no_html=True,
        yolo=_StubYolo(returns=[Detection(100.0, 100.0, 200.0, 200.0, 0.9, 2, track_id=5)]),
        ir_detector=IRDetector(),
        enable_snapshotter=False,
        enable_dashboard=False,
        shutdown_grace_s=5.0,
    )
    assert rc == 0
    (session_dir,) = (tmp_path / "out").iterdir()
    return session_dir


async def _run_with(source: _FakeSource, yolo: _StubYolo, out: Path, **kwargs: Any) -> Any:
    """run_session over ``source``; returns the session's ``_meta.json``."""
    from streettracker.device.runtime import run_session

    session = run_session(
        _load_example_config(),
        cast("Any", source),
        output_root=out,
        no_html=True,
        yolo=yolo,
        ir_detector=IRDetector(),
        enable_snapshotter=False,
        enable_dashboard=False,
        shutdown_grace_s=5.0,
        **kwargs,
    )
    assert await asyncio.wait_for(session, timeout=30.0) == 0
    (session_dir,) = out.iterdir()
    meta_json = session_paths(out, session_dir.name)["meta_json"]
    return json.loads(meta_json.read_text(encoding="utf-8"))


class _SlowTracker(_StubYolo):
    """Takes longer over a frame than a file's reader does."""

    def track(self, frame: np.ndarray) -> list[Detection]:
        time.sleep(0.005)
        return super().track(frame)


async def test_a_slow_tracker_gets_every_frame_of_a_file(tmp_path: Path) -> None:
    """The reader is far ahead of the tracker. Until 2026-12 all but a few of
    these frames were thrown away."""
    frames = [(i, i / 10, _colour_frame()) for i in range(20)]
    yolo = _SlowTracker()
    meta = await _run_with(_FakeSource(frames), yolo, tmp_path / "out")
    assert [id(seen) for seen in yolo.calls] == [id(image) for _, _, image in frames]
    assert (meta["frames_processed"], meta["frames_dropped"]) == (20, 0)


async def test_a_file_session_stopped_early_leaves_no_reader_behind(tmp_path: Path) -> None:
    """The time limit ends the session while the reader waits for room. It has
    to notice by itself, because the loop then waits for the reader to end."""
    image = _colour_frame()
    source = _FakeSource([(i, i / 10, image) for i in range(100_000)])
    meta = await _run_with(source, _SlowTracker(), tmp_path / "out", duration_s=0.2)
    assert 0 < meta["frames_processed"] < 100_000
    assert source.closes == 1
    assert "frame-producer" not in [t.name for t in threading.enumerate()]


async def test_a_busy_live_tracker_goes_on_with_the_newest_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four frames arrive while the tracker works on the first. It must take
    the last of them next: the others show the street as it was before. How
    long that one waited is counted from its reading."""
    frames = [(i, i / 10, _colour_frame()) for i in range(5)]
    loop = asyncio.get_running_loop()
    tracker_busy, all_queued = threading.Event(), threading.Event()
    shutdown: list[asyncio.Event] = []

    class _Camera(_FakeSource):
        def frames(self):  # type: ignore[no-untyped-def]
            yield self._frames[0]
            tracker_busy.wait(timeout=5.0)
            yield from self._frames[1:]
            loop.call_soon_threadsafe(all_queued.set)  # runs after the last frame was queued

    class _BusyYolo(_StubYolo):
        def track(self, frame: np.ndarray) -> list[Detection]:
            tracker_busy.set()
            all_queued.wait(timeout=5.0)
            time.sleep(0.05)
            if frame is frames[-1][2]:
                loop.call_soon_threadsafe(shutdown[0].set)
            return super().track(frame)

    monkeypatch.setattr(
        runtime_mod, "install_signal_handlers", lambda _loop, event: shutdown.append(event)
    )
    yolo = _BusyYolo()
    meta = await _run_with(_Camera(frames, is_file=False), yolo, tmp_path / "out")
    assert [id(seen) for seen in yolo.calls] == [id(frames[0][2]), id(frames[4][2])]
    assert (meta["frames_processed"], meta["frames_dropped"]) == (2, 3)
    assert meta["frame_times"]["wait"]["n"] == 1  # the first frame loads the model
    assert meta["frame_times"]["wait"]["p50_ms"] >= 49.0


async def test_run_session_records_how_slow_it_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A live session on a device with free clocks and a tracker that can't
    keep up: the journal warns at the start, and the metadata accounts for
    every frame the camera sent."""
    from streettracker.device.runtime import run_session

    frames = [(i, i / 10, _colour_frame()) for i in range(20)]
    loop = asyncio.get_running_loop()
    shutdown: list[asyncio.Event] = []

    class _SlowYolo(_StubYolo):
        """Needs longer per frame than the source leaves it. Asks the session
        to stop at the last frame, which is never dropped, so that every other
        frame has been processed or dropped by then."""

        def track(self, frame: np.ndarray) -> list[Detection]:
            time.sleep(0.02)
            if frame is frames[-1][2]:
                loop.call_soon_threadsafe(shutdown[0].set)
            return super().track(frame)

    def _capture_shutdown(_loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
        shutdown.append(event)

    monkeypatch.setattr(runtime_mod, "install_signal_handlers", _capture_shutdown)
    monkeypatch.setattr(runtime_mod, "read_clocks", lambda: DeviceClocks(306, 612, power_mode=0))
    with caplog.at_level(logging.WARNING, logger="streettracker.device.runtime"):
        await run_session(
            _load_example_config(),
            cast("Any", _FakeSource(frames, is_file=False)),
            output_root=tmp_path / "out",
            yolo=_SlowYolo(),
            ir_detector=IRDetector(),
            enable_snapshotter=False,
            enable_dashboard=False,
            shutdown_grace_s=5.0,
        )
    (session_dir,) = (tmp_path / "out").iterdir()
    files = session_paths(session_dir.parent, session_dir.name)
    meta = json.loads(files["meta_json"].read_text(encoding="utf-8"))
    assert meta["frames_dropped"] > 0
    assert meta["frames_processed"] + meta["frames_dropped"] == len(frames)
    assert meta["device_clocks"] == {"gpu_min_mhz": 306, "gpu_max_mhz": 612, "power_mode": 0}
    assert "GPU clock is not locked (306 to 612 MHz)" in caplog.text
    assert "--clocks-only" in caplog.text


@pytest.mark.parametrize("clocks", [DeviceClocks(612, 612, power_mode=0), None])
async def test_run_session_is_quiet_about_locked_or_unknown_clocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    clocks: DeviceClocks | None,
) -> None:
    monkeypatch.setattr(runtime_mod, "read_clocks", lambda: clocks)
    with caplog.at_level(logging.WARNING, logger="streettracker.device.runtime"):
        await _run_one_frame_session(tmp_path)
    assert "clock" not in caplog.text


async def test_run_session_drains_active_tracks_on_the_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = runtime_mod.finalize_track
    drained: list[tuple[int, bool]] = []

    def recording(c: SessionContext, tr: BufferedTrack) -> None:
        try:
            asyncio.get_running_loop()
            on_loop = True
        except RuntimeError:
            on_loop = False
        drained.append((tr.id, on_loop))
        real(c, tr)

    monkeypatch.setattr(runtime_mod, "finalize_track", recording)
    await _run_one_frame_session(tmp_path)
    assert drained == [(5, True)]


async def test_run_session_writes_its_outputs_when_a_drain_finalise_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(c: SessionContext, tr: BufferedTrack) -> None:
        raise RuntimeError("no running event loop")

    monkeypatch.setattr(runtime_mod, "finalize_track", failing)
    session_dir = await _run_one_frame_session(tmp_path)

    files = session_paths(session_dir.parent, session_dir.name)
    assert json.loads(files["data_json"].read_text(encoding="utf-8")) == []
    assert files["meta_json"].exists()
    assert files["hourly_json"].exists()


class _PassingCar(_StubYolo):
    """One car, further along on every frame."""

    def track(self, frame: np.ndarray) -> list[Detection]:
        super().track(frame)
        x = 100.0 + 150.0 * len(self.calls)
        return [Detection(x - 60, 150.0, x + 60, 250.0, 0.9, 2, track_id=5)]


async def test_a_session_with_everything_on_ends_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """What only the live tracker uses: the camera's pictures, the page it
    serves, the clean-up of old pictures and the door zone. At the end the
    last picture is waited for, the files are written, and only then is the
    rest closed."""
    from streettracker.device.runtime import run_session

    asked: list[str] = []

    async def camera(request: web.Request) -> web.Response:
        asked.append(request.query_string)
        await asyncio.sleep(0.1)
        return web.Response(body=b"\xff\xd8\xff" + bytes(200))

    order: list[str] = []
    contexts: list[SessionContext] = []

    def noting(owner: Any, name: str, note: str) -> None:
        real = getattr(owner, name)

        def sync(*args: Any, **kwargs: Any) -> Any:
            order.append(note)
            contexts.extend(a for a in args if isinstance(a, SessionContext))
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, sync)

    noting(runtime_mod, "_drain_active", "drain")
    noting(runtime_mod, "_close_open_ir_period", "infrared")
    noting(runtime_mod, "settle_html_write", "page")
    noting(runtime_mod, "write_session_outputs", "files")
    noting(EventLog, "close", "log")
    noting(IREventLog, "close", "infrared log")

    served: list[tuple[Path, str, int]] = []
    cleaned: list[tuple[Path, float, int]] = []

    async def dashboard(directory: Path, *, host: str, port: int) -> Any:
        served.append((directory, host, port))

        async def stop() -> None:
            order.append("dashboard")

        return SimpleNamespace(stop=stop)

    async def clean_up(parent: Path, *, interval_s: float, keep_days: int) -> None:
        cleaned.append((parent, interval_s, keep_days))
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            order.append("clean-up")
            raise

    monkeypatch.setattr(runtime_mod, "start_dashboard", dashboard)
    monkeypatch.setattr(runtime_mod, "run_cleanup_task", clean_up)
    door = DoorZone(polygon_frac=[[0.9, 0.0], [1.0, 0.0], [1.0, 1.0], [0.9, 1.0]])
    monkeypatch.setattr(DoorZone, "load", lambda: door)

    app = web.Application()
    app.router.add_get("/cgi-bin/api.cgi", camera)
    async with TestServer(app) as server:
        cfg = _load_example_config()
        gate = cfg.snapshot.snap_gate
        assert gate is not None and server.port is not None
        whole_picture = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        gate = dataclasses.replace(
            gate,
            polygon_frac=whole_picture,
            t_usable_frac=(0.0, 1.0),
            pipeline_interval_ms=1,
            pipeline_max_per_track=1,
        )
        cfg = dataclasses.replace(
            cfg,
            camera=dataclasses.replace(cfg.camera, ip="127.0.0.1", username="u", password="p&w"),
            ports=dataclasses.replace(cfg.ports, http=server.port),
            http=dataclasses.replace(cfg.http, host="127.0.0.1", port=8123),
            snapshot=dataclasses.replace(cfg.snapshot, snap_gate=gate, keep_days=3),
        )
        out = tmp_path / "out"
        with caplog.at_level(logging.INFO, logger="streettracker.device.runtime"):
            rc = await run_session(
                cfg,
                cast("Any", _FakeSource([(i, float(i), _colour_frame()) for i in range(3)])),
                output_root=out,
                yolo=_PassingCar(),
                ir_detector=IRDetector(),
                shutdown_grace_s=5.0,
            )
    assert rc == 0
    assert "frame-producer" not in [t.name for t in threading.enumerate()]
    assert order == [
        "drain",
        "infrared",
        "page",
        "files",
        "log",
        "infrared log",
        "log",
        "clean-up",
        "dashboard",
    ]

    (session_dir,) = out.iterdir()
    assert served == [(session_dir, "127.0.0.1", 8123)]
    assert cleaned == [(out, 3600.0, 3)]
    assert asked == ["cmd=Snap&channel=0&user=u&password=p%26w"]
    files = session_paths(out, session_dir.name)
    (record,) = json.loads(files["data_json"].read_text(encoding="utf-8"))
    assert record["main_snaps"] == [1]  # it landed after the last frame
    assert (session_dir / "vehicle_5_main_1.jpg").exists()
    assert files["summary_html"].exists()
    assert contexts[0].door_zone is door
    assert "door zone loaded: 4 vertices" in caplog.text
    assert "session ended: 3 frames (0 more dropped), 1 records kept (of 1 raw)" in caplog.text


@pytest.mark.parametrize("wanted_by", ["the settings", "the caller"])
async def test_a_session_starts_only_what_both_ask_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wanted_by: str
) -> None:
    """``streettracker batch`` switches the live parts off in its call, and an
    install can switch them off in its settings."""
    from streettracker.device.runtime import run_session

    def must_not_start(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("not asked for")

    monkeypatch.setattr(runtime_mod, "start_dashboard", must_not_start)
    monkeypatch.setattr(runtime_mod, "run_cleanup_task", must_not_start)
    snapshotters: list[Any] = []
    real = runtime_mod.write_session_outputs

    def write(ctx: SessionContext, **kwargs: Any) -> None:
        snapshotters.append(ctx.snapshotter)
        real(ctx, **kwargs)

    monkeypatch.setattr(runtime_mod, "write_session_outputs", write)
    cfg = _load_example_config()
    assert cfg.snapshot.enabled and cfg.snapshot.keep_days > 0 and cfg.http.enabled
    if wanted_by == "the caller":
        cfg = dataclasses.replace(
            cfg,
            http=dataclasses.replace(cfg.http, enabled=False),
            snapshot=dataclasses.replace(cfg.snapshot, enabled=False, keep_days=0),
        )
    on = wanted_by == "the caller"
    rc = await run_session(
        cfg,
        cast("Any", _FakeSource([])),
        output_root=tmp_path / "out",
        no_html=True,
        yolo=_StubYolo(),
        ir_detector=IRDetector(),
        enable_snapshotter=on,
        enable_dashboard=on,
        shutdown_grace_s=2.0,
    )
    assert (rc, snapshotters) == (0, [None])


async def test_the_detector_is_built_from_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only when none is passed in, and only then is its package imported."""
    import sys

    from streettracker.device.runtime import run_session

    built: list[tuple[Any, dict[str, Any]]] = []

    def tracker(engine: Path, **settings: Any) -> _StubYolo:
        built.append((engine, settings))
        return _StubYolo()

    module = SimpleNamespace(UltralyticsTracker=tracker)
    monkeypatch.setitem(sys.modules, "streettracker.inference.ultralytics_runner", module)
    cfg = _load_example_config()
    rc = await run_session(
        cfg,
        cast("Any", _FakeSource([])),
        output_root=tmp_path / "out",
        no_html=True,
        enable_snapshotter=False,
        enable_dashboard=False,
        shutdown_grace_s=2.0,
    )
    assert rc == 0
    inference = cfg.inference
    assert built == [
        (
            inference.engine_path,
            {
                "conf": inference.conf_threshold,
                "iou": inference.iou_threshold,
                "class_filter": inference.vehicle_classes,
                "input_size": inference.input_size,
            },
        )
    ]


# ----------------------------------------------------------------------
# End-of-session JSON: each file replaced in one step, _data.json last, so a
# session with a _data.json has all three whole (common/recover.py relies on
# a missing _data.json to spot a session that never finished shutting down).


def test_write_session_outputs_writes_data_json_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    finalize_track(ctx, _moving_track())
    order: list[str] = []
    real = runtime_mod.atomic_write_json

    def recording(path: Path, obj: Any, **kwargs: Any) -> None:
        order.append(path.name)
        real(path, obj, **kwargs)

    monkeypatch.setattr(runtime_mod, "atomic_write_json", recording)
    monkeypatch.setattr(output_mod, "atomic_write_json", recording)
    write_session_outputs(ctx, no_html=True, no_json=False)

    assert order == [
        "session_test_hourly.json",
        "session_test_meta.json",
        "session_test_data.json",
    ]


def test_session_outputs_cut_short_leave_no_data_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = _build_ctx(tmp_path)
    ctx.frame_h = _FRAME_H
    finalize_track(ctx, _moving_track())

    def dies_on_meta(meta: Any, path: Path) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(output_mod, "save_meta_json", dies_on_meta)
    with pytest.raises(OSError):
        write_session_outputs(ctx, no_html=True, no_json=False)

    paths = session_paths(tmp_path, "session_test")
    assert paths["hourly_json"].exists()
    assert not paths["data_json"].exists()
