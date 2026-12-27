"""Read the plates in a pulled session's main snaps.

    streettracker alpr-run <session_dir> [--detector-model NAME]
                                         [--ocr-model NAME]
                                         [--crop-mode fullframe|hint]
                                         [--ghost-mask PATH]
                                         [--limit N]

Writes ``<session>_alpr.json`` and ``<session>_alpr_by_track.json`` into
``session_dir``. Plate crops land under
``session_dir/alpr_crops/preferred/``.

Ported from NanoTracker's ``alpr/cli/run.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from streettracker.analysis.alpr.base import OCR_CONF_METHOD
from streettracker.analysis.alpr.plate_colour import PLATE_COLOUR_METHOD, mark_colour_suspects
from streettracker.analysis.alpr.runner import Detector, PipelineRunner
from streettracker.analysis.alpr.staticfilter import find_static_spots, mark_static_suspects
from streettracker.analysis.snap_assets import (
    discover_vehicle_snaps,
    image_size,
    load_bbox_index,
    load_done_bbox_index,
    read_ahead,
    resolve_bbox_hint,
    resolve_bbox_hint_window,
    snap_rate,
    took_no_vehicle_snaps,
)
from streettracker.common.fileio import atomic_write_text, read_json, require_json
from streettracker.common.records import (
    BestRead,
    PlateReadRow,
    PlateRollup,
    PlateStamps,
    TrackReads,
    TrackRow,
)
from streettracker.common.recover import needs_recovery, not_finalised_reason
from streettracker.common.session_files import SessionFiles

_Snap = tuple[Path, int, int, str]  # the picture, its track, its number, the track's class
_Box = tuple[int, int, int, int]


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="streettracker alpr-run",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("session_dir", type=Path)
    # There is only one pipeline now. Older command lines still name it, and so
    # does a control panel that was started before 2026-12-26's change.
    ap.add_argument("--pipeline", choices=("preferred",), help=argparse.SUPPRESS)
    ap.add_argument(
        "--detector-model",
        default="yolo-v9-t-640-license-plate-end2end",
        help=(
            "open-image-models alias for the plate detector. "
            "Default bumped 2026-05-25 from yolo-v9-t-384 (which finds 0%% "
            "of plates on full 4K snaps -- after the detector's internal "
            "10x downscale a 100 px plate becomes ~10 px, sub-detection)."
        ),
    )
    ap.add_argument(
        "--ocr-model",
        default="global-plates-mobile-vit-v2-model",
        help="fast-plate-ocr model alias for the plate OCR.",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N images (0 = all).",
    )
    ap.add_argument(
        "--plate-pad-frac",
        type=float,
        default=0.10,
        help=(
            "Padding (fraction of plate-bbox side length) added around the "
            "detected plate before the OCR crop. Default 0.10. The "
            "2026-05-30 garbage analysis found 74%% of high-conf misreads "
            "were 6 chars (one short of a 7-char UK plate) -- the OCR fed a "
            "plate with an edge character clipped. A larger pad (try 0.25-"
            "0.35) gives the OCR the whole plate to segment."
        ),
    )
    ap.add_argument(
        "--pre-crop",
        action="store_true",
        help=(
            "Pre-crop the largest vehicle bbox (ultralytics YOLOv8n on COCO "
            "classes car/bus/truck) before feeding the plate detector. "
            "Recovers near-100%% of the no-read tracks from the 2026-05-25 "
            "soak's diagnostic sample, at the cost of ~+30%% per-image "
            "runtime. See "
            "src/streettracker/analysis/alpr/precrop.py for the docstring "
            "with the empirical comparison."
        ),
    )
    ap.add_argument(
        "--vehicle-model",
        default=None,
        help=(
            "Ultralytics YOLO model used for the vehicle stage. Defaults "
            "to yolov8m for --crop-mode fullframe (full-frame detection "
            "needs the accuracy) and yolov8n for the legacy hint path. "
            "Auto-downloads on first use."
        ),
    )
    ap.add_argument(
        "--crop-mode",
        choices=("fullframe", "hint"),
        default="fullframe",
        help=(
            "How the plate detector's crop is targeted. 'fullframe' "
            "(default since 2026-07-28): detect vehicles on the whole "
            "snap, keep on-road candidates, rank by distance to the "
            "bbox hint and take the best plate detection -- the "
            "offline E1 re-score showed the recorded bboxes sit a "
            "median ~510 px from the car in the image, and this path "
            "lifted the R->L per-car canonical rate from 7-10%% to "
            "75-93%% on the same images. 'hint' restores the legacy "
            "hint-window crop behaviour (with --pre-crop as before)."
        ),
    )
    ap.add_argument(
        "--road-polygon",
        type=Path,
        default=Path(".claude/triggers_proposal.json"),
        help=(
            "JSON with the operator-traced road outline as fractional "
            "vertices (triggers_proposal.json schema: vertices_frac). "
            "Used by --crop-mode fullframe to reject off-road vehicles "
            "(driveways, parked forecourts). Missing file = no on-road "
            "filter, with a notice."
        ),
    )
    ap.add_argument(
        "--hint-lookahead",
        type=int,
        default=3,
        help=(
            "Build each snap's pre-crop hint as the UNION of the track's "
            "fire-time bboxes for snaps i..i+N (default 3). The 4K HTTP "
            "snap lands ~0.7-1.3s after the fire decision (p50 710ms) and "
            "a moving car exits its fire-time bbox in that gap -- the "
            "2026-06-10 triage of 99 R->L failures attributed 96%% of "
            "them to exactly this. Consecutive fires are 300-400ms apart, "
            "so the i..i+3 union covers the car's real observed positions "
            "over the latency window; at end-of-track the window is "
            "extrapolated from the last observed step instead. 0 restores "
            "the single-bbox legacy hint."
        ),
    )
    ap.add_argument(
        "--no-static-filter",
        action="store_true",
        help=(
            "Disable the automatic static-plate filter. By default, "
            "detections that recur at a fixed 4K position (while the "
            "tracked car moves, or across many distinct tracks with "
            "near-identical box size) are marked static_suspect in "
            "<session>_alpr.json, excluded from the per-track rollup, "
            "and summarised in <session>_static_plates.json. This is "
            "the dynamic successor to --ghost-mask: parked cars move "
            "between sessions, so a hand-traced rect can't keep up -- "
            "e.g. FD61PVX re-parked outside its masked spot and "
            "contributed 49 canonical 'reads' to passing R->L tracks "
            "across the 2026-06/07 soaks."
        ),
    )
    ap.add_argument(
        "--no-colour-check",
        action="store_true",
        help=(
            "Disable the plate-colour check. By default each read's plate "
            "crop is classified white (front) or yellow (rear); a read "
            "whose colour contradicts its track's direction belongs to "
            "another car, so it is marked colour_suspect and excluded "
            "from the per-track rollup (review E1.3, 2026-10-04)."
        ),
    )
    ap.add_argument(
        "--ghost-mask",
        type=Path,
        default=None,
        help=(
            "Path to a JSON file with parked-car/no-go rects in 4K snap "
            'coords. Schema: {"source_size": [w, h], "rects_4k": '
            "[[x1, y1, x2, y2], ...]}. Each rect is zero-filled on the "
            "image before detection so the plate detector cannot see "
            "stationary plates that aren't from passing traffic. "
            "Eliminates the parked-car aliasing surfaced by Step 9 of "
            "the ANPR tuning loop (docs/history/anpr_tuning.md)."
        ),
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    session_dir: Path = args.session_dir
    if not session_dir.is_dir():
        print(f"not a directory: {session_dir}", file=sys.stderr)
        return 2

    # A folder of loose snaps is fine; a session that hasn't ended is not.
    if needs_recovery(session_dir):
        print(f"[alpr] {not_finalised_reason(session_dir)}", file=sys.stderr)
        return 2

    snaps = discover_vehicle_snaps(session_dir)
    if not snaps and not took_no_vehicle_snaps(session_dir):
        print(f"no vehicle_*_main_*.jpg snaps in {session_dir}", file=sys.stderr)
        return 1
    if args.limit > 0:
        snaps = snaps[: args.limit]
    print(f"[alpr] {len(snaps)} vehicle snaps")

    runner = _build_pipeline(args) if snaps else None  # the models take seconds to load
    boxes = _load_car_boxes(session_dir, pre_crop=args.pre_crop)
    ghost_rects, ghost_src = _load_ghost_mask(args.ghost_mask)
    if ghost_rects:
        print(f"[alpr] ghost mask: {len(ghost_rects)} rect(s) loaded (source_size={ghost_src})")

    reads: list[PlateReadRow] = []
    if runner is not None:
        reads = _read_plates(
            runner,
            snaps,
            boxes,
            session_dir / "alpr_crops" / runner.name,
            lookahead=args.hint_lookahead,
            ghost_rects=ghost_rects,
            ghost_source_size=ghost_src,
        )
    files = SessionFiles(session_dir)
    if not args.no_static_filter:
        _mark_static_plates(reads, snaps, boxes, files, crop_mode=args.crop_mode)
    if not args.no_colour_check:
        _mark_other_cars_plates(reads, session_dir)

    atomic_write_text(files.alpr, json.dumps(reads, indent=2))
    print(f"[alpr] wrote {files.alpr}")
    atomic_write_text(files.alpr_by_track, json.dumps(_rollup_by_track(reads), indent=2))
    print(f"[alpr] wrote {files.alpr_by_track}")
    _report_unreadable(reads)
    return 0


@dataclass(frozen=True, slots=True)
class _CarBoxes:
    """Where the tracker saw each snap's car, in sub-stream pixels: when the
    snap was asked for, and (from 2026-06-13 on) when it had landed."""

    asked: dict[tuple[int, int], _Box]
    landed: dict[tuple[int, int], _Box]
    sub_size: tuple[int, int] | None

    def hint(self, snap: _Snap, *, lookahead: int) -> _Box | None:
        """Where to look for the car, in the picture's own pixels. ``None``
        when nobody saw it: the detectors then fall back to whatever they do
        (PreCrop to its vehicle model, the others to the full image)."""
        image_path, tid, snap_index, _cls = snap
        if lookahead > 0:
            return resolve_bbox_hint_window(
                image_path,
                tid,
                snap_index,
                self.asked,
                self.sub_size,
                lookahead=lookahead,
                done_index=self.landed,
            )
        return resolve_bbox_hint(image_path, tid, snap_index, self.asked, self.sub_size)


def _load_car_boxes(session_dir: Path, *, pre_crop: bool) -> _CarBoxes:
    """The boxes the session's records hold. There are none in a folder of
    loose snaps, nor in a session recorded before the runtime kept them."""
    asked, sub_size = load_bbox_index(session_dir)
    landed = load_done_bbox_index(session_dir)
    if landed:
        print(
            f"[alpr] {len(landed)} completion-time bboxes available "
            f"(exact car positions; window fallback for the rest)"
        )
    if asked:
        print(
            f"[alpr] loaded {len(asked)} per-snap bboxes "
            f"(sub-stream {sub_size}); pre-crop hints active"
        )
    elif pre_crop:
        print(
            "[alpr] no per-snap bboxes in data.json -- pre-crop will "
            "use the YOLO largest-vehicle-bbox fallback (older session?)"
        )
    return _CarBoxes(asked, landed, sub_size)


def _read_plates(
    runner: PipelineRunner,
    snaps: list[_Snap],
    boxes: _CarBoxes,
    crop_dir: Path,
    *,
    lookahead: int,
    ghost_rects: list[_Box],
    ghost_source_size: tuple[int, int] | None,
) -> list[PlateReadRow]:
    """Every snap's result, as the row it becomes in ``_alpr.json``. The panel
    reads its progress from the ``N/total done`` lines."""
    print(f"[alpr] running pipeline: {runner.name}")
    reads: list[PlateReadRow] = []
    start = time.perf_counter()
    pictures = read_ahead(path for path, *_ in snaps)
    for i, (snap, image) in enumerate(zip(snaps, pictures, strict=True), 1):
        image_path, tid, snap_index, cls = snap
        result = runner.run(
            image_path,
            tid,
            snap_index,
            cls,
            crop_dir,
            image=image,
            bbox_hint=boxes.hint(snap, lookahead=lookahead),
            ghost_rects=ghost_rects,
            ghost_source_size=ghost_source_size,
        )
        reads.append(result.to_json())
        if i % 10 == 0 or i == len(snaps):
            print(f"  [{runner.name}] {i}/{len(snaps)} done")
        if result.error == "imread_failed" and _is_empty(str(image_path)):
            # Nothing to fix (see _report_unreadable), so not an ERROR line
            # for the panel's issue scanner.
            print(f"  [{runner.name}] {image_path.name}: skipped (empty file)")
        elif result.error:
            print(f"  [{runner.name}] {image_path.name}: ERROR {result.error}")
    print(f"[alpr] {runner.name}: {snap_rate(len(snaps), time.perf_counter() - start)}")
    return reads


def _mark_static_plates(
    reads: list[PlateReadRow],
    snaps: list[_Snap],
    boxes: _CarBoxes,
    files: SessionFiles,
    *,
    crop_mode: str,
) -> None:
    """Mark the reads of plates that stand still (parked cars), and write the
    map of them."""
    # The box at landing is the car's true position; older sessions only have
    # the one at firing, which still gives the affine-consistency check
    # something to work with.
    spots, consistent = find_static_spots(
        reads, {**boxes.asked, **boxes.landed}, boxes.sub_size, _first_snap_size(snaps)
    )
    n_suspect = mark_static_suspects(reads, spots, consistent)
    atomic_write_text(
        files.static_plates,
        json.dumps(
            {
                # Provenance stamp: which crop path produced this
                # session's ALPR results. The control panel reads it
                # to badge sessions as re-enriched (fullframe) vs
                # needing a re-run -- see control.local_sessions.session_info.
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "crop_mode": crop_mode,
                "ocr_conf": OCR_CONF_METHOD,
                "spots": spots,
                "n_suspect_reads": n_suspect,
            },
            indent=2,
        ),
    )
    print(
        f"[alpr] static-plate filter: {len(spots)} static spot(s), "
        f"{n_suspect} detection(s) marked static_suspect "
        f"(excluded from the by-track rollup); map -> {files.static_plates.name}"
    )


def _mark_other_cars_plates(reads: list[PlateReadRow], session_dir: Path) -> None:
    """Mark the reads whose plate has the wrong colour for the way the track
    was going: it is on another car."""
    colour = mark_colour_suspects(reads, session_dir, _direction_by_track(session_dir))
    _stamp(session_dir, {"plate_colour": PLATE_COLOUR_METHOD})
    print(
        f"[alpr] plate-colour check: {colour['suspect']} read(s) marked colour_suspect "
        f"(plate colour contradicts the track's direction; excluded from the rollup); "
        f"labels { {k: v for k, v in colour.items() if k != 'suspect'} }"
    )


def _report_unreadable(reads: list[PlateReadRow]) -> None:
    """Say how many snaps couldn't be opened and what to do about it, in one
    line for the operator and the panel's issue detector instead of an error
    per record.

    An unreadable snap is no processing fault. It is almost always a full-size
    file of zeros, or one cut short, left by an interrupted pull, which another
    pull puts right. A 0-byte snap is a different case: it was empty on the
    device itself, the one being written when it lost power or crashed (pull
    reports these as a NOTE too), so pulling it again won't help."""
    unreadable = [r for r in reads if r.get("error") == "imread_failed"]
    n_empty = sum(1 for r in unreadable if _is_empty(r.get("image_path")))
    n_corrupt = len(unreadable) - n_empty
    if n_corrupt:
        print(
            f"[alpr] WARNING: {n_corrupt}/{len(reads)} snaps unreadable "
            f"({100.0 * n_corrupt / len(reads):.1f}%) -- corrupt/zero-filled inputs, most "
            f"likely an interrupted pull. Re-run `streettracker pull --skip-existing` "
            f"for this session to re-fetch them (fixed to overwrite corrupt "
            f"local files), then re-run alpr-run."
        )
    if n_empty:
        print(
            f"[alpr] NOTE: {n_empty} snap(s) are empty (0 bytes), normally because the "
            f"device lost power or crashed while writing them; they were skipped and a "
            f"re-pull only helps if the device still holds them intact."
        )


def _is_empty(image_path: str | None) -> bool:
    try:
        return image_path is not None and Path(image_path).stat().st_size == 0
    except OSError:
        return False


def _first_snap_size(snaps: list[_Snap]) -> tuple[int, int] | None:
    """Pixel size of the first readable snap (header-only read).

    The static filter needs it to scale sub-stream car bboxes into
    snap coords. All snaps in a session share one main-stream
    resolution, so the first is representative.
    """
    for image_path, _tid, _snap, _cls in snaps:
        size = image_size(image_path)
        if size is not None:
            return size
    return None


def _load_ghost_mask(
    path: Path | None,
) -> tuple[list[_Box], tuple[int, int] | None]:
    """Load parked-car/no-go rects from a per-install JSON file.

    Schema: ``{"source_size": [w, h], "rects_4k": [[x1,y1,x2,y2], ...]}``.
    ``source_size`` is the pixel resolution the rect coords were
    captured in (typically the actual snap dimensions at the time of
    capture). The runner scales each rect to the current snap's
    dimensions at apply time, so the mask survives resolution changes
    (e.g. Reolink firmware that changes the main-stream resolution).
    Reolink snaps on this install are 4512x2512 despite the colloquial
    "4K" label, so ``source_size`` for the live mask is [4512, 2512],
    not [3840, 2160]. Empty / missing returns ``([], None)``.
    """
    if path is None:
        return [], None
    if not path.exists():
        print(f"[alpr] --ghost-mask {path}: not found, ignoring", file=sys.stderr)
        return [], None
    try:
        spec = require_json(path)
    except (OSError, json.JSONDecodeError) as e:
        print(f"[alpr] --ghost-mask {path}: parse error ({e}), ignoring", file=sys.stderr)
        return [], None
    rects = spec.get("rects_4k") or []
    out: list[_Box] = []
    for r in rects:
        try:
            x1, y1, x2, y2 = (int(v) for v in r)
        except (TypeError, ValueError):
            continue
        if x2 > x1 and y2 > y1:
            out.append((x1, y1, x2, y2))
    src = spec.get("source_size")
    src_size: tuple[int, int] | None = None
    if isinstance(src, list) and len(src) == 2:
        try:
            src_size = (int(src[0]), int(src[1]))
        except (TypeError, ValueError):
            src_size = None
    return out, src_size


def _load_road_polygon(path: Path | None) -> list[tuple[float, float]] | None:
    """Fractional road-outline vertices for the fullframe crop path
    (see :func:`streettracker.analysis.alpr.fullframe.load_road_polygon`)."""
    from streettracker.analysis.alpr.fullframe import load_road_polygon

    return load_road_polygon(path, log_prefix="[alpr]")


def _build_pipeline(args: argparse.Namespace) -> PipelineRunner:
    """The plate detector and the OCR, aimed at each snap the way the flags say."""
    poly_frac = _load_road_polygon(args.road_polygon) if args.crop_mode == "fullframe" else None

    from streettracker.analysis.alpr.preferred import (
        FastPlateOcrRecognizer,
        OpenImageModelsDetector,
    )

    detector: Detector = OpenImageModelsDetector(args.detector_model)
    if args.crop_mode == "fullframe":
        from streettracker.analysis.alpr.fullframe import TrajectoryCropDetector

        detector = TrajectoryCropDetector(
            plate_detector=detector,
            vehicle_model=args.vehicle_model or "yolov8m.pt",
            road_polygon_frac=poly_frac,
        )
    elif args.pre_crop:
        from streettracker.analysis.alpr.precrop import PreCropDetector

        detector = PreCropDetector(
            plate_detector=detector,
            vehicle_model=args.vehicle_model or "yolov8n.pt",
            # Motion-window hints are wide; restore tight-crop resolution
            # by vehicle-detecting INSIDE the window before plate-detection.
            vehicle_stage_in_hint=args.hint_lookahead > 0,
        )
    return PipelineRunner(
        name="preferred",
        detector=detector,
        recognizer=FastPlateOcrRecognizer(args.ocr_model),
        plate_pad_frac=args.plate_pad_frac,
    )


def _direction_by_track(session_dir: Path) -> dict[int, str]:
    """``track_id -> direction`` from the session's ``data.json`` (empty
    when it's missing, which leaves every read unflagged)."""
    records: list[TrackRow] | None = read_json(SessionFiles(session_dir).data)
    out: dict[int, str] = {}
    for r in records if isinstance(records, list) else []:
        try:
            out[int(r["track_id"])] = str(r.get("direction") or "")
        except (AttributeError, KeyError, TypeError, ValueError):  # AttributeError: not an object
            continue
    return out


def _stamp(session_dir: Path, stamps: PlateStamps) -> None:
    """Merge provenance stamps into ``<session>_static_plates.json``."""
    path = SessionFiles(session_dir).static_plates
    data: PlateStamps | None = read_json(path)
    data = {**(data if isinstance(data, dict) else {}), **stamps}
    atomic_write_text(path, json.dumps(data, indent=2))


def _rollup_by_track(records: list[PlateReadRow]) -> PlateRollup:
    """Per-track best-of-N + consensus rollup.

    For each ``(pipeline, track_id)``:
    * ``best_<pipeline>``: the single read with the highest
      ``ocr_conf`` (legacy behaviour, kept for backward compat).
    * ``consensus_<pipeline>``: the confidence-weighted character-vote
      consensus across all of the track's reads above
      :data:`consensus.MIN_INPUT_CONF`. Often outperforms the best-of-N
      pick when individual reads are low-conf but agree -- see
      :func:`streettracker.analysis.alpr.consensus.consensus_plate`.

    Both fields land in the per-track rollup so downstream consumers
    can pick whichever is appropriate for their use case.
    """
    from streettracker.analysis.alpr.consensus import consensus_plate

    by_pipe_track: dict[str, dict[int, BestRead]] = defaultdict(dict)
    by_pipe_track_all: dict[str, dict[int, list[PlateReadRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in records:
        p = r["pipeline"]
        tid = r["track_id"]
        text = r.get("ocr_text")
        if not text:
            continue
        if r.get("static_suspect") or r.get("colour_suspect"):
            # Static-plate reads (parked cars / fixed scene objects
            # swept into the crop window) and reads whose plate colour
            # contradicts the track's direction (another car's plate:
            # analysis.alpr.plate_colour) must not become a track's
            # best read or vote in its consensus -- that's exactly the
            # mis-attribution these filters exist to stop.
            continue
        cur_best = by_pipe_track[p].get(tid)
        if cur_best is None or (r.get("ocr_conf") or 0) > (cur_best.get("ocr_conf") or 0):
            by_pipe_track[p][tid] = {
                "track_id": tid,
                "snap_index": r["snap_index"],
                "image": r["image"],
                "ocr_text": text,
                "ocr_conf": r.get("ocr_conf"),
                "ocr_char_probs": r.get("ocr_char_probs"),
                "det_conf": r.get("det_conf"),
                # Persist the canonical-UK-plate annotation through to the
                # best-per-track rollup so downstream aggregators
                # (vehicles.py, dvsa-label) can filter without re-running
                # the regex.
                "canonical_uk_shape": r.get("canonical_uk_shape"),
            }
        by_pipe_track_all[p][tid].append(r)

    # The names of a row's other fields hold the pipeline's.
    tracks: dict[int, dict[str, Any]] = {}
    for pipe, by_tid in by_pipe_track.items():
        for tid, best in by_tid.items():
            # Other snaps of the track that read exactly the same string:
            # corroboration for the combined plate gate (analysis.alpr.gate).
            best["n_agree"] = sum(
                1
                for r in by_pipe_track_all[pipe].get(tid, [])
                if r.get("ocr_text") == best["ocr_text"] and r["snap_index"] != best["snap_index"]
            )
            tracks.setdefault(tid, {"track_id": tid})[f"best_{pipe}"] = best
    for pipe, by_tid_reads in by_pipe_track_all.items():
        for tid, reads in by_tid_reads.items():
            c = consensus_plate(reads)
            if c is not None:
                tracks.setdefault(tid, {"track_id": tid})[f"consensus_{pipe}"] = c

    rows = sorted(tracks.values(), key=lambda r: r["track_id"])
    return {"tracks": cast("list[TrackReads]", rows)}


if __name__ == "__main__":
    raise SystemExit(main())
