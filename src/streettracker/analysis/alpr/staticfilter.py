"""Static-plate suppression for per-image ALPR results.

The pre-crop hint windows are wide (fire->completion union, motion
lookahead), so crops routinely include *stationary* plates that aren't
the tracked car's: parked cars in driveways/roadside and plate-shaped
fixed scene objects. Those produce two corruptions:

* confident garbage reads from tiny background plates (the 2026-07-27
  R->L decomposition found ~half of failed R->L detections recur at a
  fixed 4K position while the tracked car moves), and
* *canonical* reads of a parked car credited to whichever track was
  passing (e.g. FD61PVX contributed 49 canonical "reads" to moving
  R->L tracks after it re-parked outside the static ghost-mask rect).

The single operator-traced ghost-mask rect can't keep up with where
residents actually park, so this module derives the static map from the
session's own evidence. The discriminator is **affine consistency**,
not raw image motion -- near the road's vanishing point a *genuine*
receding plate barely moves in pixel space, so "plate stayed put while
the car moved" would flag half the legitimate reads. Instead, for two
snaps of one track we predict where the plate *should* be at snap B by
holding its position fixed relative to the car bbox (translation +
scale), and compare:

* genuine plate: actual motion tracks the prediction (it is attached
  to the car);
* parked/background plate: the prediction moves with the car, the
  actual detection doesn't.

Pairs whose predicted motion is small (vanishing zone, crawling car)
are treated as *unknown*, never static -- conservative by design.
A cross-track rule additionally catches spots dominated by single-snap
tracks: many distinct tracks detecting a plate at one tight position
with near-identical box width is a parked-plate signature.

Detections near a static spot are annotated ``static_suspect`` (kept in
``<session>_alpr.json`` for inspection) and excluded from the per-track
rollup, so downstream consumers (``vehicles``, ``dvsa-label``, the
showcase) never see them. Detections that *pass* the affine-consistency
test with their own track are immune from marking even inside a spot --
a moving car legitimately drives its plate through the pixels where
someone else is parked. The spot map itself is persisted as
``<session>_static_plates.json``.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from streettracker.common.records import PlateReadRow, StaticSpot

_Box = tuple[float, float, float, float]

# A within-track pair is informative only when the affine prediction
# says the plate should have moved at least this far (4K px). Below
# this the pair is ambiguous (vanishing zone / crawling car) and never
# seeds a spot.
DEFAULT_MIN_PREDICTED_PX = 30.0

# Actual motion at most this fraction of predicted motion => static.
DEFAULT_STATIC_MOTION_FRAC = 0.35

# Actual-vs-predicted residual within this fraction of predicted
# (plus a small pixel floor) => the det provably moves with its car
# and becomes immune from marking.
DEFAULT_CONSISTENT_RESID_FRAC = 0.35
DEFAULT_CONSISTENT_RESID_FLOOR_PX = 10.0

# Cross-track spot thresholds (parked plates seen mostly by
# single-snap tracks): many distinct tracks, tight position, near-
# identical detected width. Deliberately strict -- near the vanishing
# point every car's plate passes through almost the same pixels.
DEFAULT_CROSS_MIN_TRACKS = 8
DEFAULT_CROSS_POS_SD_PX = 12.0
DEFAULT_CROSS_WIDTH_RSD = 0.12

# Spatial cluster cell size / spot match radius (4K px).
DEFAULT_RADIUS_PX = 28.0
DEFAULT_MARK_RADIUS_PX = 35.0

# Clamp on the det centre's bbox-relative coords used by the affine
# prediction, so a detection far outside the car bbox can't produce a
# wildly extrapolated prediction when the bbox rescales.
_UV_CLAMP = 3.0


def _center(bbox: list[int] | _Box) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _predicted_motion(
    det_c: tuple[float, float],
    car_a: _Box,
    car_b: _Box,
) -> tuple[float, float]:
    """Where should a car-attached point at ``det_c`` (snap A) move by
    snap B, given the car bbox went from ``car_a`` to ``car_b``?

    Holds the point's bbox-relative position (u, v) fixed across the
    bbox's translation + scale change. Returns the predicted (dx, dy).
    """
    aw = max(car_a[2] - car_a[0], 1.0)
    ah = max(car_a[3] - car_a[1], 1.0)
    u = (det_c[0] - car_a[0]) / aw
    v = (det_c[1] - car_a[1]) / ah
    u = max(-_UV_CLAMP, min(_UV_CLAMP, u))
    v = max(-_UV_CLAMP, min(_UV_CLAMP, v))
    bw = car_b[2] - car_b[0]
    bh = car_b[3] - car_b[1]
    px = car_b[0] + u * bw
    py = car_b[1] + v * bh
    return (px - det_c[0], py - det_c[1])


@dataclass(frozen=True, slots=True)
class _Detection:
    """A plate found in one snap, in the snap's own pixels."""

    cx: float
    cy: float
    width: float
    track_id: int
    snap_index: int
    text: str


def _detections(records: list[PlateReadRow]) -> list[_Detection]:
    dets: list[_Detection] = []
    for r in records:
        bb = r.get("det_bbox")
        # Reads from the fullframe bottom-centre retry are often parked
        # cars; learning spots from them flagged moving cars' plates that
        # pass the same pixels. mark_static_suspects still checks them.
        if not bb or r.get("bottom_retry"):
            continue
        cx, cy = _center(bb)
        dets.append(
            _Detection(
                cx=cx,
                cy=cy,
                width=float(bb[2] - bb[0]),
                track_id=int(r["track_id"]),
                snap_index=int(r["snap_index"]),
                text=r.get("ocr_text") or "",
            )
        )
    return dets


def _compare_with_the_car(
    dets: list[_Detection],
    car_index: dict[tuple[int, int], tuple[int, int, int, int]],
    scale: tuple[float, float],
    *,
    min_predicted_px: float,
    static_motion_frac: float,
) -> tuple[set[int], set[tuple[int, int]]]:
    """The affine test, on every two snaps of a track: did the plate move the
    way its car did? Returns the numbers of the detections that stayed put,
    and the ``(track_id, snap_index)`` of those that went with the car."""
    sx, sy = scale
    by_track: dict[int, list[tuple[int, _Box]]] = defaultdict(list)
    for i, d in enumerate(dets):
        bb = car_index.get((d.track_id, d.snap_index))
        if bb is not None:
            by_track[d.track_id].append((i, (bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy)))

    stayed: set[int] = set()
    went_along: set[tuple[int, int]] = set()
    for seen in by_track.values():
        for (ia, car_a), (ib, car_b) in combinations(seen, 2):
            a, b = dets[ia], dets[ib]
            pred = _predicted_motion((a.cx, a.cy), car_a, car_b)
            pred_mag = math.hypot(*pred)
            if pred_mag < min_predicted_px:
                continue  # ambiguous: vanishing zone / crawling car
            act = (b.cx - a.cx, b.cy - a.cy)
            resid = math.hypot(act[0] - pred[0], act[1] - pred[1])
            if math.hypot(*act) <= static_motion_frac * pred_mag:
                stayed |= {ia, ib}
            elif resid <= (
                DEFAULT_CONSISTENT_RESID_FRAC * pred_mag + DEFAULT_CONSISTENT_RESID_FLOOR_PX
            ):
                went_along |= {(a.track_id, a.snap_index), (b.track_id, b.snap_index)}
    return stayed, went_along


def _many_tracks_one_plate(
    dets: list[_Detection], *, min_tracks: int, pos_sd_px: float, width_rsd: float
) -> bool:
    """The (strict) cross-track rule: many tracks found a plate at one tight
    position, always about as wide."""
    if len({d.track_id for d in dets}) < min_tracks:
        return False
    pos_sd = max(statistics.pstdev([d.cx for d in dets]), statistics.pstdev([d.cy for d in dets]))
    widths = [d.width for d in dets]
    mean_w = statistics.fmean(widths)
    w_rsd = statistics.pstdev(widths) / mean_w if mean_w > 0 else 1.0
    return pos_sd <= pos_sd_px and w_rsd <= width_rsd


def _spot(dets: list[_Detection], source: str) -> StaticSpot:
    return {
        "cx": round(statistics.fmean(d.cx for d in dets), 1),
        "cy": round(statistics.fmean(d.cy for d in dets), 1),
        "n_dets": len(dets),
        "n_tracks": len({d.track_id for d in dets}),
        "width_px": round(statistics.median(d.width for d in dets), 1),
        "source": source,
        "texts": sorted({d.text for d in dets if d.text})[:8],
    }


def find_static_spots(
    records: list[PlateReadRow],
    car_index: dict[tuple[int, int], tuple[int, int, int, int]] | None = None,
    sub_size: tuple[int, int] | None = None,
    img_size: tuple[int, int] | None = None,
    *,
    min_predicted_px: float = DEFAULT_MIN_PREDICTED_PX,
    static_motion_frac: float = DEFAULT_STATIC_MOTION_FRAC,
    cross_min_tracks: int = DEFAULT_CROSS_MIN_TRACKS,
    cross_pos_sd_px: float = DEFAULT_CROSS_POS_SD_PX,
    cross_width_rsd: float = DEFAULT_CROSS_WIDTH_RSD,
    radius_px: float = DEFAULT_RADIUS_PX,
) -> tuple[list[StaticSpot], set[tuple[int, int]]]:
    """Derive static-plate spots from a session's per-image ALPR records.

    ``car_index`` maps ``(track_id, snap_index)`` to the tracked car's
    **sub-stream** bbox (completion-time where available); ``sub_size``
    and ``img_size`` scale it into the snap's pixel space. Without
    them the affine test is skipped and only the cross-track rule runs.

    Returns ``(spots, consistent_keys)``: the spot list (``cx``/``cy``
    centroid in 4K px, ``n_dets``, ``n_tracks``, ``source``, sample
    ``texts``) sorted by ``n_dets`` descending, and the set of
    ``(track_id, snap_index)`` whose detection provably moves with its
    car (immune from marking).
    """
    dets = _detections(records)
    seeds: set[int] = set()
    consistent_keys: set[tuple[int, int]] = set()
    if car_index and sub_size and img_size and sub_size[0] > 0 and sub_size[1] > 0:
        seeds, consistent_keys = _compare_with_the_car(
            dets,
            car_index,
            (img_size[0] / sub_size[0], img_size[1] / sub_size[1]),
            min_predicted_px=min_predicted_px,
            static_motion_frac=static_motion_frac,
        )

    # Spatial clustering: a 3x3-neighbourhood cluster becomes a spot
    # when it contains affine-static seeds, or independently satisfies
    # the (strict) cross-track parked-plate signature.
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, d in enumerate(dets):
        grid[(int(d.cx // radius_px), int(d.cy // radius_px))].append(i)
    around = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    spots: list[StaticSpot] = []
    for gx, gy in grid:
        members = [i for dx, dy in around for i in grid.get((gx + dx, gy + dy), ())]
        cluster = [dets[i] for i in members]
        # Spot geometry from the seed dets when present (they are the
        # proven-static ones); otherwise from the whole cluster.
        proven = [dets[i] for i in members if i in seeds]
        if len(proven) >= 2:
            spots.append(_spot(proven, "within_track"))
        elif _many_tracks_one_plate(
            cluster,
            min_tracks=cross_min_tracks,
            pos_sd_px=cross_pos_sd_px,
            width_rsd=cross_width_rsd,
        ):
            spots.append(_spot(cluster, "cross_track"))

    # collapse near-duplicate spots from overlapping neighbourhoods
    spots.sort(key=lambda s: (-s["n_dets"], s["cx"], s["cy"]))
    kept: list[StaticSpot] = []
    for s in spots:
        if all(math.dist((s["cx"], s["cy"]), (k["cx"], k["cy"])) > radius_px for k in kept):
            kept.append(s)
    return kept, consistent_keys


def mark_static_suspects(
    records: list[PlateReadRow],
    spots: list[StaticSpot],
    consistent_keys: set[tuple[int, int]] | None = None,
    *,
    mark_radius_px: float = DEFAULT_MARK_RADIUS_PX,
) -> int:
    """Annotate records whose detection sits on a static spot.

    Adds ``static_suspect: True`` in place; returns the count marked.
    Records without a detection, and records whose detection passed the
    affine-consistency test with their own track (``consistent_keys``),
    are never marked -- a moving car may legitimately carry its plate
    through a parked car's pixels.
    """
    if not spots:
        return 0
    consistent_keys = consistent_keys or set()
    n = 0
    centres = [(s["cx"], s["cy"]) for s in spots]
    for r in records:
        bb = r.get("det_bbox")
        if not bb:
            continue
        if (int(r["track_id"]), int(r["snap_index"])) in consistent_keys:
            continue
        c = _center(bb)
        if any(math.dist(c, sc) <= mark_radius_px for sc in centres):
            r["static_suspect"] = True
            n += 1
    return n
