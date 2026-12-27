"""The speed figures of the ``/stats`` page.

Speed is recorded only in ``px/s`` (inference-frame pixels, see
``track_buffer.compute_attributes``). With a calibration (``m_per_px``) we
convert to mph: ``mph = px/s * m_per_px * 2.2369``. Without one we report px/s
labelled "relative".
"""

from __future__ import annotations

from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from streettracker.analysis.alpr.gate import PlateGate, load_plate_support, read_passes
from streettracker.analysis.dvsa import is_canonical_uk_plate
from streettracker.analysis.track_results import load_by_track
from streettracker.common.filememo import FileMemo
from streettracker.common.records import BestRead, TrackReads, TrackRow
from streettracker.common.session_files import SessionFiles
from streettracker.web.aggregate import resolve_image_urls
from streettracker.web.stats_tally import N_FASTEST

# m/s -> mph.
MPH_PER_M_S = 2.2369362920544
# "Fastest by make / by colour" leaderboards: rank groups by *mean* speed.
# On this residential street the whole speed distribution is compressed
# (~6-9 mph), so most groups sit inside each other's confidence intervals --
# a naive top-N is dominated by tiny, noisy groups. Guard both ends: only
# rank a group with at least this many tracks, and carry n + a 95% margin on
# each row so the UI can show how uncertain the ranking is.
N_SPEED_RANK = 5
_SPEED_RANK_MIN_N = 40


def speed_factor(m_per_px: float | None) -> float | None:
    """mph per (px/s), or ``None`` when uncalibrated."""
    return None if m_per_px is None else m_per_px * MPH_PER_M_S


def display_speed(px_s: float, factor: float | None) -> float:
    """px/s -> display unit (mph if calibrated, else px/s), rounded."""
    return round(px_s * factor, 1) if factor is not None else round(px_s)


def speed_hist(speeds: list[float], factor: float | None) -> list[dict[str, Any]]:
    """Histogram of speeds in the display unit. mph -> 5-wide buckets;
    px/s -> 25-wide buckets. Empty input -> []."""
    if not speeds:
        return []
    width = 5.0 if factor is not None else 25.0
    disp = [s * factor if factor is not None else s for s in speeds]
    top = max(disp)
    n_buckets = int(top // width) + 1
    counts = [0] * n_buckets
    for v in disp:
        counts[min(int(v // width), n_buckets - 1)] += 1
    return [
        {"lo": round(i * width, 1), "hi": round((i + 1) * width, 1), "n": c}
        for i, c in enumerate(counts)
    ]


def speed_ranking(
    groups: dict[str, list[float]],
    factor: float | None,
    unit: str,
    *,
    min_n: int = _SPEED_RANK_MIN_N,
    top: int = N_SPEED_RANK,
) -> list[dict[str, Any]]:
    """Rank groups (make / colour) by mean speed, fastest first.

    Only groups with >= ``min_n`` tracks qualify (a mean over a handful of
    tracks is meaningless on this compressed distribution). Each row carries
    the sample size and a 95% margin (1.96 * standard error of the mean) in
    the display unit, so the UI can show the ranking's uncertainty rather than
    implying a hard order. Input speeds are px/s; ``factor`` converts to mph.
    """
    rows: list[dict[str, Any]] = []
    for name, speeds in groups.items():
        if len(speeds) < min_n:
            continue
        disp = [s * factor if factor is not None else s for s in speeds]
        n = len(disp)
        mean = sum(disp) / n
        var = sum((x - mean) ** 2 for x in disp) / (n - 1) if n > 1 else 0.0
        margin = 1.96 * (var**0.5) / (n**0.5)
        rows.append(
            {
                "name": name,
                "n": n,
                "mean": round(mean, 1),
                "margin": round(margin, 1),
                "unit": unit,
            }
        )
    rows.sort(key=lambda r: r["mean"], reverse=True)
    return rows[:top]


def _track_snap(
    session_dir: Path,
    prefix: str,
    track_id: int,
    record: TrackRow,
    *,
    preferred: str | None = None,
) -> str | None:
    """A 4K snap of the track that exists on disk: ``preferred`` when it
    does, else the one where the car's box was largest (closest to the
    camera; completion-time boxes over fire-time ones), else ``None``."""
    if preferred and (session_dir / preferred).is_file():
        return preferred
    snaps = record.get("main_snaps") or []
    boxes = record.get("main_snap_bboxes_done") or record.get("main_snap_bboxes") or []

    def area(i: int) -> int:
        b = boxes[i] if i < len(boxes) else None
        return (b[2] - b[0]) * (b[3] - b[1]) if b else -1

    for i in sorted(range(len(snaps)), key=area, reverse=True):
        name = f"{prefix}_{track_id}_main_{snaps[i]}.jpg"
        if (session_dir / name).is_file():
            return name
    return None


def _best_reads_by_track(path: Path) -> dict[int, BestRead]:
    """``track_id -> best preferred read`` from one ``_alpr_by_track.json``
    (empty when the file is missing or unreadable)."""
    rows: dict[int, TrackReads] = load_by_track(path)
    return {tid: best for tid, row in rows.items() if (best := row.get("best_preferred"))}


# A session's best reads, remembered until its rollup changes. Only the
# sessions that hold one of the fastest tracks are ever loaded.
_BEST_READS: FileMemo[dict[int, BestRead]] = FileMemo(max_entries=64)


def fastest_cars(
    output_root: Path,
    fastest_raw: list[tuple[float, str, TrackRow]],
    factor: float | None,
    unit: str,
    *,
    gate: PlateGate,
) -> list[dict[str, Any]]:
    """Top-N fastest tracks, with existence-checked thumbnails and a plate link
    when the track resolved to a canonical plate that passes ``gate`` (the
    shared plate gate). The gate decides only the plate.

    The thumbnail is the tracker's own crop of the car (the HQ crop, else the
    tile): a fast car has often left the frame, or shrunk to a speck, by the
    time its 4K snap lands ~0.7 s after the fire, and a box picked from the
    4K frame can be the wrong vehicle. Without a crop on disk (an
    ``--only-main`` session pulled before 2026-10-04 and not backfilled with
    ``pull --crops-only``) it falls back to the best read's snap whatever its
    confidence, else the track's closest 4K snap on disk. ``full`` is the 4K
    snap."""
    top = sorted(fastest_raw, key=lambda x: x[0], reverse=True)[:N_FASTEST]
    if not top:
        return []
    support = load_plate_support(output_root) if gate.needs_support else None

    # Best reads of each session that holds one of the top tracks.
    best_reads: dict[str, dict[int, BestRead]] = {}
    for sess in {s for _sp, s, _r in top}:
        path = SessionFiles(output_root / sess).alpr_by_track
        best_reads[sess] = _BEST_READS.get(str(path), [path], partial(_best_reads_by_track, path))

    out: list[dict[str, Any]] = []
    for sp, sess, r in top:
        tid = r["track_id"]
        best = best_reads[sess].get(tid)
        plate = None
        plate_raw = best.get("ocr_text") if best else None
        if best and plate_raw and read_passes(gate, best, support):
            norm = plate_raw.strip().upper().replace(" ", "")
            plate = norm if is_canonical_uk_plate(norm) else None
        prefix = r.get("asset_prefix") or "vehicle"
        read_from = best.get("image") if best else None
        snap = _track_snap(output_root / sess, prefix, tid, r, preferred=read_from)
        thumb, full, _small = resolve_image_urls(
            output_root, sess, tid, prefix=prefix, best_image=snap, prefer_hq=True
        )
        dt = datetime.fromisoformat(r["time_start"])
        out.append(
            {
                "plate": plate,
                "speed_px_s": round(sp, 1),
                "speed": display_speed(sp, factor),
                "unit": unit,
                "date": dt.date().isoformat(),
                "time": dt.strftime("%H:%M"),
                "direction": r.get("direction"),
                "session": sess,
                "track_id": tid,
                "thumb": thumb,
                "full": full,
            }
        )
    return out
