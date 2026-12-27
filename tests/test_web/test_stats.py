"""build_stats() + the /stats HTTP surface, on synthetic sessions.

Covers bucketing (by camera-local time_start, incl. a session spanning two
dates), direction counts, day-of-week, 15-min buckets, the weekday×hour heatmap,
fastest-track selection (ordering, glitch filter, plate resolution, image URLs),
speed averages, the px/s↔mph calibration, and make/colour distributions.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from streettracker.common.schema import TrackRecord
from streettracker.web.server import build_app
from streettracker.web.stats import build_stats
from streettracker.web.stats_patterns import infer_schedules
from streettracker.web.stats_speeds import MPH_PER_M_S, speed_ranking
from streettracker.web.stats_tally import DOW, Tally, session_tally

_FAKE_JPEG = b"\xff\xd8\xff\xe0X\xff\xd9"


def _track(
    tid: int,
    *,
    date: str = "2026-05-26",
    hhmmss: str = "09:00:00",
    direction: str = "left to right",
    speed: float = 100.0,
    color: str = "white",
    ndet: int = 20,
    cls: str = "car",
) -> TrackRecord:
    start = f"{date}T{hhmmss}+01:00"
    unix = datetime.fromisoformat(start).timestamp()
    return TrackRecord(
        track_id=tid,
        class_id=2 if cls == "car" else 0,
        class_name=cls,
        time_start=start,
        time_end=start,
        time_start_unix=unix,
        time_end_unix=unix + 5,
        time_start_s=0.0,
        time_end_s=5.0,
        duration_visible=5.0,
        direction=direction,
        speed_px_s=speed,
        color=color,
        lane="middle",
        avg_confidence=0.9,
        displacement_px=speed * 5,
        net_displacement_px=speed * 5,
        num_detections=ndet,
        asset_prefix="vehicle" if cls == "car" else "person",
        main_snaps=[1],
    )


def _mk_session(
    root: Path,
    name: str,
    tracks: list[TrackRecord],
    *,
    dvsa: dict | None = None,
    alpr: dict | None = None,
    images: bool = True,
) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / f"{name}_data.json").write_text(json.dumps([asdict(t) for t in tracks]))
    if dvsa is not None:
        (d / f"{name}_dvsa_labels.json").write_text(json.dumps(dvsa))
    if alpr is not None:
        (d / f"{name}_alpr_by_track.json").write_text(json.dumps(alpr))
    if images:
        for t in tracks:
            (d / f"vehicle_{t.track_id}_main_1.jpg").write_bytes(_FAKE_JPEG)
            (d / f"vehicle_{t.track_id}_hq.jpg").write_bytes(_FAKE_JPEG)
            (d / f"vehicle_{t.track_id}.jpg").write_bytes(_FAKE_JPEG)
    return d


def _alpr(*reads: tuple[int, str, float]) -> dict:
    return {
        "tracks": [
            {
                "track_id": tid,
                "best_preferred": {
                    "track_id": tid,
                    "snap_index": 1,
                    "image": f"vehicle_{tid}_main_1.jpg",
                    "ocr_text": plate,
                    "ocr_conf": conf,
                    "det_conf": 0.85,
                },
            }
            for tid, plate, conf in reads
        ]
    }


# ----------------------------------------------------------------------
# The numbers at the top of the page


def test_the_headline_numbers(tmp_path: Path) -> None:
    """Worked out by hand, over two sessions and three days. Each session has
    a part in every number, so none is right without the other's."""
    l2r, r2l = "left to right", "right to left"
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [
            _track(1, date="2026-05-26", hhmmss="09:05:00", direction=l2r, speed=30.0),
            _track(2, date="2026-05-26", hhmmss="09:20:00", direction=r2l, speed=60.0),
            _track(3, date="2026-05-26", hhmmss="09:25:00", direction=l2r, speed=80.0),
            _track(4, date="2026-05-26", hhmmss="17:10:00", direction=l2r, speed=20.0),
        ],
    )
    _mk_session(
        tmp_path,
        "session_20260528_090000",
        [
            _track(1, date="2026-05-28", hhmmss="09:16:00", direction=r2l, speed=100.0),
            _track(2, date="2026-05-28", hhmmss="09:50:00", direction=r2l, speed=12.0),
            _track(3, date="2026-05-29", hhmmss="17:12:00", direction=r2l, speed=120.0),
            # Nobody knows which way this one went. It is a car all the same,
            # but no part of the shares and quarters, which go by direction.
            _track(4, date="2026-05-29", hhmmss="17:50:00", direction="stationary", speed=44.0),
        ],
    )
    s = build_stats(tmp_path)
    assert s.overall == {
        "total_journeys": 8,
        "n_sessions": 2,
        "n_days": 3,
        "date_from": "2026-05-26",
        "date_to": "2026-05-29",
        "pct_l2r": 43,  # 3 of the 7 with a direction
        "pct_r2l": 57,
        "busiest_date": {"date": "2026-05-26", "total": 4},
        "busiest_hour": {"hour": 9, "total": 5},
        "peak_quarter": {"start": "09:15", "total": 3},  # 09:16, 09:20, 09:25
        "per_day_mean": 2.7,
    }
    assert (s.speed["avg_all"], s.speed["avg_l2r"], s.speed["avg_r2l"]) == (58, 43, 73)
    assert [(b["lo"], b["hi"], b["n"]) for b in s.speed["hist"]] == [
        (0.0, 25.0, 2),
        (25.0, 50.0, 2),
        (50.0, 75.0, 1),
        (75.0, 100.0, 1),
        (100.0, 125.0, 2),
    ]


def test_the_arrival_waves_come_from_every_session(tmp_path: Path) -> None:
    """Five cars arrive (right to left) at 09:00 on four Mondays and leave an
    hour later. Two Mondays are in each session, and two are too few."""
    mondays = ["2026-06-01", "2026-06-08", "2026-06-15", "2026-06-22"]
    for part in (mondays[:2], mondays[2:]):
        tracks = [
            _track(len(part) * 10 * i + j, date=date, hhmmss=at, direction=direction)
            for i, date in enumerate(part)
            for j, (at, direction) in enumerate(
                [("09:00:00", "right to left"), ("10:00:00", "left to right")] * 5, 1
            )
        ]
        _mk_session(tmp_path, f"session_{part[0].replace('-', '')}_080000", tracks, images=False)
    assert build_stats(tmp_path).schedules == [
        {
            "wd": 0,
            "weekday": "Mon",
            "arrive": "09:00",
            "stay_min": 60,
            "leave": "10:00",
            "cars_per_time": 5.0,
            "days_seen": 4,
            "days_covered": 4,
            "confidence": "high",
        }
    ]


# ----------------------------------------------------------------------
# Bucketing


def test_daily_direction_counts(tmp_path: Path) -> None:
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [
            _track(1, date="2026-05-26", direction="left to right"),
            _track(2, date="2026-05-26", direction="right to left"),
            _track(3, date="2026-05-26", direction="left to right"),
        ],
    )
    s = build_stats(tmp_path)
    assert s.overall["total_journeys"] == 3
    day = next(x for x in s.daily if x["date"] == "2026-05-26")
    assert (day["l2r"], day["r2l"], day["total"]) == (2, 1, 3)
    assert s.overall["pct_l2r"] == 67 and s.overall["pct_r2l"] == 33


def test_session_spanning_two_dates_splits(tmp_path: Path) -> None:
    # One session dir whose tracks fall on two calendar dates by time_start.
    _mk_session(
        tmp_path,
        "session_20260601_173815",
        [
            _track(1, date="2026-06-01", hhmmss="23:50:00"),
            _track(2, date="2026-06-02", hhmmss="00:10:00"),
        ],
    )
    s = build_stats(tmp_path)
    dates = {x["date"] for x in s.daily}
    assert dates == {"2026-06-01", "2026-06-02"}


def test_clock_change_repeat_hour_counts_each_pass_once(tmp_path: Path) -> None:
    """BST ends 2026-10-25: local 01:00-02:00 happens twice (+01:00, then
    +00:00). Each pass counts once, on its own camera-local date and hour, so
    hour 1 that Sunday holds two clock-hours of traffic (wall-clock
    semantics; an observed-hours denominator is review E3.4's job)."""
    stamps = [
        "2026-10-25T00:30:00+01:00",
        "2026-10-25T01:30:00+01:00",
        "2026-10-25T01:30:00+00:00",  # the repeated hour, an hour later
        "2026-10-25T02:30:00+00:00",
    ]
    tracks = [replace(_track(i + 1), time_start=ts) for i, ts in enumerate(stamps)]
    _mk_session(tmp_path, "session_20261024_090000", tracks)
    s = build_stats(tmp_path)
    assert s.daily == [{"date": "2026-10-25", "l2r": 4, "r2l": 0, "total": 4}]
    sunday = s.heatmap[6]
    assert (sunday[0], sunday[1], sunday[2]) == (1, 2, 1)


def test_dow_and_heatmap(tmp_path: Path) -> None:
    date = "2026-05-26"
    wd = datetime.fromisoformat(f"{date}T12:00:00+01:00").weekday()
    _mk_session(
        tmp_path,
        "session_20260526_120000",
        [
            _track(1, date=date, hhmmss="12:05:00"),
            _track(2, date=date, hhmmss="12:40:00"),
        ],
    )
    s = build_stats(tmp_path)
    assert s.dow[DOW[wd]]["total"] == 2
    assert s.heatmap[wd][12] == 2


def test_15min_buckets(tmp_path: Path) -> None:
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [
            _track(1, hhmmss="09:07:00", direction="left to right"),  # bucket 36
            _track(2, hhmmss="09:22:00", direction="right to left"),  # bucket 37
        ],
    )
    s = build_stats(tmp_path)
    buckets = s.by_day_15min["2026-05-26"]
    assert buckets[36]["l2r"] == 1 and buckets[36]["r2l"] == 0
    assert buckets[37]["r2l"] == 1


def test_infer_schedules_finds_recurring_wave() -> None:
    # A wave of arrivals at 09:00 every Monday, with a matching departure wave
    # 60 min later, should surface as a Monday schedule row (~09:00, ~60 min).
    mondays = [
        "2026-06-01",
        "2026-06-08",
        "2026-06-15",
        "2026-06-22",
        "2026-06-29",
        "2026-07-06",
    ]
    arrivals: dict[int, list[tuple[str, int]]] = {0: []}
    departures: dict[int, list[tuple[str, int]]] = {0: []}
    for d in mondays:
        arrivals[0] += [(d, 9 * 60)] * 15  # 09:00 arrival wave (R->L)
        departures[0] += [(d, 10 * 60)] * 15  # 10:00 departure wave (L->R)
    sched = infer_schedules(arrivals, departures)
    mon = [r for r in sched if r["weekday"] == "Mon"]
    assert mon, "expected a Monday wave"
    top = mon[0]
    assert top["arrive"] == "09:00"
    assert top["stay_min"] == 60
    assert top["days_seen"] == 6
    assert top["confidence"] == "high"


def test_infer_schedules_ignores_sparse_noise() -> None:
    # A couple of scattered arrivals on too few dates is not a schedule.
    arrivals = {2: [("2026-06-03", 600), ("2026-06-10", 700)]}
    assert infer_schedules(arrivals, {}) == []


def test_persons_excluded(tmp_path: Path) -> None:
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [
            _track(1, cls="car"),
            _track(2, cls="person"),
        ],
    )
    assert build_stats(tmp_path).overall["total_journeys"] == 1


# ----------------------------------------------------------------------
# Speed + fastest


def test_speed_avg_by_direction_pxs(tmp_path: Path) -> None:
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [
            _track(1, direction="left to right", speed=100.0),
            _track(2, direction="left to right", speed=200.0),
            _track(3, direction="right to left", speed=60.0),
        ],
    )
    s = build_stats(tmp_path)
    assert s.speed_unit == "px/s"
    assert s.speed["avg_l2r"] == 150  # (100+200)/2 rounded
    assert s.speed["avg_r2l"] == 60


def test_mph_calibration(tmp_path: Path) -> None:
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [
            _track(1, direction="left to right", speed=100.0),
        ],
    )
    s = build_stats(tmp_path, m_per_px=0.05)
    assert s.speed_unit == "mph"
    expected = round(100.0 * 0.05 * MPH_PER_M_S, 1)  # ~11.2
    assert s.speed["avg_l2r"] == expected
    assert s.speed["fastest"][0]["speed"] == expected
    assert s.speed["fastest"][0]["unit"] == "mph"


def test_fastest_ordering_glitch_filter_and_plate(tmp_path: Path) -> None:
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [
            _track(1, speed=120.0, ndet=20),  # plated, solid
            _track(2, speed=999.0, ndet=3),  # glitch: too few detections -> excluded
            _track(3, speed=80.0, ndet=20),
        ],
        alpr=_alpr((1, "AB12CDE", 0.97)),
    )
    s = build_stats(tmp_path)
    fast = s.speed["fastest"]
    assert [f["track_id"] for f in fast] == [1, 3]  # glitch 2 excluded, sorted desc
    assert fast[0]["plate"] == "AB12CDE"  # canonical plate resolved
    assert fast[0]["thumb"] and fast[0]["full"]  # existence-checked image urls
    assert fast[1]["plate"] is None  # track 3 had no read


def test_fastest_non_canonical_plate_not_linked(tmp_path: Path) -> None:
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1, speed=120.0)],
        alpr=_alpr((1, "GARBAGE9", 0.99)),
    )
    assert build_stats(tmp_path).speed["fastest"][0]["plate"] is None


def test_fastest_plate_follows_the_shared_plate_gate(
    tmp_path: Path, _isolated_plate_conf_config: Path
) -> None:
    # A 0.85 read is below the default 0.9 gate, so the car shows unplated;
    # once configs/alpr.json sets 0.8, the same read links the plate.
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1, speed=120.0)],
        alpr=_alpr((1, "AB12CDE", 0.85)),
    )
    assert build_stats(tmp_path).speed["fastest"][0]["plate"] is None
    _isolated_plate_conf_config.parent.mkdir(parents=True)
    _isolated_plate_conf_config.write_text(json.dumps({"plate_conf_threshold": 0.8}))
    assert build_stats(tmp_path).speed["fastest"][0]["plate"] == "AB12CDE"


def test_fastest_plate_under_the_combined_gate(
    tmp_path: Path, _isolated_plate_conf_config: Path
) -> None:
    # Combined gate: a lone 0.85 read stays unplated; once another session's
    # track also reads the plate (support 2), the fastest car links it.
    _isolated_plate_conf_config.parent.mkdir(parents=True)
    _isolated_plate_conf_config.write_text(json.dumps({"plate_gate": "combined"}))
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1, speed=120.0)],
        alpr=_alpr((1, "AB12CDE", 0.85)),
    )
    assert build_stats(tmp_path).speed["fastest"][0]["plate"] is None
    _mk_session(
        tmp_path,
        "session_20260527_090000",
        [_track(2, date="2026-05-27", speed=50.0)],
        alpr=_alpr((2, "AB12CDE", 0.5)),
    )
    assert build_stats(tmp_path).speed["fastest"][0]["plate"] == "AB12CDE"


def test_fastest_picture_does_not_depend_on_the_plate_gate(tmp_path: Path) -> None:
    # An --only-main session (no tile / hq): a 0.5 read is below the gate, so
    # no plate, but its snap is still the car's picture.
    d = _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1, speed=120.0)],
        alpr=_alpr((1, "AB12CDE", 0.5)),
        images=False,
    )
    (d / "vehicle_1_main_1.jpg").write_bytes(_FAKE_JPEG)
    fast = build_stats(tmp_path).speed["fastest"][0]
    assert fast["plate"] is None
    assert fast["thumb"] == fast["full"] == "/images/session_20260526_090000/vehicle_1_main_1.jpg"


def test_fastest_without_a_read_shows_the_closest_snap_on_disk(tmp_path: Path) -> None:
    # No ALPR read at all: fall back to the snap with the largest box that is
    # on disk (snap 3 is largest but missing, so snap 2), preferring the
    # completion-time boxes.
    rec = replace(
        _track(1, speed=120.0),
        main_snaps=[1, 2, 3],
        main_snap_bboxes=[[0, 0, 90, 90], [0, 0, 10, 10], [0, 0, 5, 5]],
        main_snap_bboxes_done=[[0, 0, 10, 10], [0, 0, 50, 50], [0, 0, 80, 80]],
    )
    d = _mk_session(tmp_path, "session_20260526_090000", [rec], images=False)
    for n in (1, 2):
        (d / f"vehicle_1_main_{n}.jpg").write_bytes(_FAKE_JPEG)
    fast = build_stats(tmp_path).speed["fastest"][0]
    assert fast["thumb"] == "/images/session_20260526_090000/vehicle_1_main_2.jpg"


def test_fastest_picture_is_the_trackers_crop_of_the_car(tmp_path: Path) -> None:
    # A fast car has often left the frame before its 4K snap lands, so the
    # thumbnail is the tracker's own crop: HQ first, then the tile; the 4K
    # snap stays the full-size link.
    d = _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1, speed=120.0), _track(2, speed=110.0)],
        alpr=_alpr((1, "AB12CDE", 0.97)),
    )
    (d / "vehicle_2_hq.jpg").unlink()
    fast = build_stats(tmp_path).speed["fastest"]
    base = "/images/session_20260526_090000"
    assert fast[0]["thumb"] == f"{base}/vehicle_1_hq.jpg"
    assert fast[0]["full"] == f"{base}/vehicle_1_main_1.jpg"
    assert fast[1]["thumb"] == f"{base}/vehicle_2.jpg"


def test_fastest_with_no_snap_on_disk_has_no_picture(tmp_path: Path) -> None:
    _mk_session(tmp_path, "session_20260526_090000", [_track(1, speed=120.0)], images=False)
    fast = build_stats(tmp_path).speed["fastest"][0]
    assert fast["thumb"] is None and fast["full"] is None


# ----------------------------------------------------------------------
# Make / colour


def _colour_sidecar(d: Path, colours: dict[int, str]) -> None:
    (d / f"{d.name}_colour_by_track.json").write_text(
        json.dumps(
            {"tracks": [{"track_id": t, "colour": c, "conf": 0.9} for t, c in colours.items()]}
        )
    )


def test_make_dedupe_across_sessions(tmp_path: Path) -> None:
    dv = {
        "labels": {
            "AB12CDE": {"make": "FORD", "track_ids": [1]},
            "LA68EWY": {"make": "FIAT", "track_ids": [1]},
        }
    }
    _mk_session(tmp_path, "session_20260526_090000", [_track(1)], dvsa=dv)
    # Same FORD plate again in a later session -> counted once; add a VW.
    _mk_session(
        tmp_path,
        "session_20260527_090000",
        [_track(2, date="2026-05-27")],
        dvsa={
            "labels": {
                "AB12CDE": {"make": "FORD", "track_ids": [2]},
                "GL74JYW": {"make": "VOLKSWAGEN", "track_ids": [2]},
            }
        },
    )
    makes = dict(build_stats(tmp_path).makes)
    assert makes == {"FORD": 1, "FIAT": 1, "VOLKSWAGEN": 1}


def test_make_chart_carries_the_uk_benchmark(tmp_path: Path) -> None:
    """Top makes come with each make's share of identified cars and its UK
    share (DfT licensed cars, age-matched to the identified cars' years)."""
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1), _track(2)],
        dvsa={
            "labels": {
                "AB12CDE": {"make": "FORD", "year": 2019, "track_ids": [1]},
                "LA68EWY": {"make": "TOYOTA", "year": 2023, "track_ids": [2]},
            }
        },
    )
    b = build_stats(tmp_path).makes_benchmark
    assert b is not None and b["n_cars"] == 2 and b["n_with_year"] == 2
    rows = {r["make"]: r for r in b["rows"]}
    assert rows["FORD"]["share"] == 0.5
    assert 0 < rows["FORD"]["uk_share"] < 0.2 and 0 < rows["TOYOTA"]["uk_share"] < 0.2


async def test_stats_page_draws_the_uk_ticks(client: TestClient) -> None:
    html = await (await client.get("/stats")).text()
    assert "function makebars" in html


def test_make_chart_skips_orphan_labels(tmp_path: Path) -> None:
    """A cached DVSA label with no current track_ids (cleared by the plate
    gate, beacon suppression or re-enrichment) is not a car on the street --
    but the same plate still counts where another session attributes it."""
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1)],
        dvsa={
            "labels": {
                "AB12CDE": {"make": "FORD", "track_ids": []},  # orphan here...
                "LA68EWY": {"make": "FIAT", "track_ids": []},  # ...and everywhere
                "GL74JYW": {"make": "VOLKSWAGEN"},  # pre-track_ids row: orphan
            }
        },
    )
    _mk_session(
        tmp_path,
        "session_20260527_090000",
        [_track(2, date="2026-05-27")],
        dvsa={"labels": {"AB12CDE": {"make": "FORD", "track_ids": [2]}}},
    )
    assert dict(build_stats(tmp_path).makes) == {"FORD": 1}


def test_colour_distribution(tmp_path: Path) -> None:
    d = _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(1), _track(2), _track(3)],
    )
    _colour_sidecar(d, {1: "white", 2: "white", 3: "black"})
    colours = dict(build_stats(tmp_path).colours)
    assert colours == {"white": 2, "black": 1}


def test_hsv_colour_never_used(tmp_path: Path) -> None:
    """The low-res HSV `color` field drifts light cars to black/blue, so a
    track with no DVSA or CNN colour counts as unknown, never as its HSV
    vote -- in the mix chart and on the fastest-by-colour board."""
    _mk_session(
        tmp_path,
        "session_20260526_090000",
        [_track(i, color="black") for i in range(1, 41)],
    )
    s = build_stats(tmp_path)
    assert dict(s.colours) == {"unknown": 40}
    assert s.fastest_colours == []


def test_speed_ranking_orders_gates_and_annotates() -> None:
    """speed_ranking: fastest-first, sample-size gated, n + 95% margin carried."""
    groups = {
        "FAST": [200.0] * 50,  # tight, big -> top, tiny margin
        "SLOW": [100.0] * 50,
        "NOISY": [500.0, 100.0] * 25,  # big spread -> wide margin, n=50
        "TINY": [999.0] * 5,  # below min_n -> excluded despite huge mean
    }
    rows = speed_ranking(groups, factor=None, unit="px/s", min_n=40, top=5)
    assert [r["name"] for r in rows] == ["NOISY", "FAST", "SLOW"]  # mean 300>200>100
    assert "TINY" not in {r["name"] for r in rows}  # gated out
    fast = next(r for r in rows if r["name"] == "FAST")
    assert fast["n"] == 50 and fast["mean"] == 200.0 and fast["margin"] == 0.0
    noisy = next(r for r in rows if r["name"] == "NOISY")
    assert noisy["margin"] > fast["margin"]  # uncertainty is surfaced
    assert all(r["unit"] == "px/s" for r in rows)


def test_speed_ranking_top_n_limit() -> None:
    groups = {name: [float(100 + i)] * 40 for i, name in enumerate("ABCDEFG")}
    assert len(speed_ranking(groups, factor=None, unit="px/s", min_n=40, top=5)) == 5


def test_fastest_by_make_and_colour_through_build_stats(tmp_path: Path) -> None:
    """Integration: fastest_makes / fastest_colours populate, gate on sample
    size, and convert to mph under a calibration."""
    ford = [_track(i, speed=150.0) for i in range(1, 41)]  # 40 red FORDs
    audi = [_track(i, speed=300.0) for i in range(41, 80)]  # 39 blue AUDIs -> gated
    d = _mk_session(
        tmp_path,
        "session_20260526_090000",
        ford + audi,
        dvsa={
            "labels": {
                "AB12CDE": {"make": "FORD", "track_ids": list(range(1, 41))},
                "LA68EWY": {"make": "AUDI", "track_ids": list(range(41, 80))},
            }
        },
    )
    _colour_sidecar(d, {i: "red" if i <= 40 else "blue" for i in range(1, 80)})
    s = build_stats(tmp_path, m_per_px=0.05)
    make_names = {r["name"] for r in s.fastest_makes}
    assert "FORD" in make_names  # 40 tracks clears the gate
    assert "AUDI" not in make_names  # 39 tracks is below _SPEED_RANK_MIN_N
    ford_row = next(r for r in s.fastest_makes if r["name"] == "FORD")
    assert ford_row["n"] == 40
    assert ford_row["mean"] == round(150.0 * 0.05 * MPH_PER_M_S, 1)  # px/s -> mph
    assert ford_row["unit"] == "mph"
    colour_names = {r["name"] for r in s.fastest_colours}
    assert "red" in colour_names  # 40 red tracks
    assert "blue" not in colour_names  # only 39


def test_colour_mix_dvsa_preferred_cnn_then_unknown(tmp_path: Path) -> None:
    """Colour mix precedence: DVSA register colour (plated) > colour CNN
    sidecar > unknown (the HSV `color` field is ignored)."""
    d = _mk_session(
        tmp_path,
        "session_col",
        [
            _track(1, color="black"),  # HSV black, but DVSA says Blue -> blue
            _track(2, color="black"),  # HSV black, but CNN says silver -> silver
            _track(3, color="green"),  # no DVSA, no CNN -> unknown
        ],
        dvsa={"labels": {"AB12CDE": {"primary_colour": "Blue", "track_ids": [1]}}},
    )
    (d / "session_col_colour_by_track.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {"track_id": 1, "colour": "grey", "conf": 0.9},  # ignored: DVSA wins
                    {"track_id": 2, "colour": "silver", "conf": 0.9},  # used: no DVSA
                ]
            }
        )
    )
    colours = dict(build_stats(tmp_path).colours)
    assert colours == {"blue": 1, "silver": 1, "unknown": 1}


def test_body_type_mix_dvsa_preferred_cnn_fallback(tmp_path: Path) -> None:
    """The body-type mix uses the DVSA-model-derived class where a plate is
    known (reliable) and the CNN sidecar only for tracks DVSA didn't cover."""
    d = _mk_session(
        tmp_path,
        "session_bt",
        [_track(1), _track(2), _track(3)],
        dvsa={
            "labels": {
                # track 1: DVSA FOCUS -> hatchback (wins over any CNN guess).
                "AB12CDE": {"make": "FORD", "model": "FOCUS", "track_ids": [1]},
            }
        },
    )
    (d / "session_bt_bodytype_by_track.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {"track_id": 1, "body_type": "van", "conf": 0.9},  # ignored: DVSA wins
                    {"track_id": 2, "body_type": "suv", "conf": 0.9},  # used: no DVSA
                    {"track_id": 3, "body_type": None, "conf": 0.2},  # unconfident: skipped
                ]
            }
        )
    )
    mix = dict(build_stats(tmp_path).bodytypes)
    assert mix == {"hatchback": 1, "suv": 1}  # track 3 has no usable body type


def test_empty_root(tmp_path: Path) -> None:
    s = build_stats(tmp_path)
    assert s.overall["total_journeys"] == 0
    assert s.daily == [] and s.makes == [] and s.speed["fastest"] == []
    assert s.bodytypes == []


# ----------------------------------------------------------------------
# HTTP surface


@pytest.fixture
def output_root(tmp_path: Path) -> Path:
    root = tmp_path / "output"
    root.mkdir()
    _mk_session(
        root,
        "session_20260526_090000",
        [
            _track(1, direction="left to right", speed=150.0),
            _track(2, direction="right to left", speed=90.0),
        ],
        dvsa={"labels": {"AB12CDE": {"make": "FORD"}}},
        alpr=_alpr((1, "AB12CDE", 0.97)),
    )
    return root


@pytest.fixture
async def client(output_root: Path) -> AsyncIterator[TestClient]:
    async with TestClient(TestServer(build_app(output_root))) as c:
        yield c


async def test_stats_page_renders(client: TestClient) -> None:
    r = await client.get("/stats")
    assert r.status == 200
    html = await r.text()
    assert "vehicle journeys" in html
    assert "const STATS" in html  # embedded data for the charts


async def test_api_stats_shape(client: TestClient) -> None:
    r = await client.get("/api/stats")
    assert r.status == 200
    data = await r.json()
    assert data["overall"]["total_journeys"] == 2
    assert {"daily", "dow", "by_day_15min", "heatmap", "speed", "makes", "colours"} <= data.keys()
    assert data["speed_unit"] == "px/s"


async def test_api_stats_mph_when_calibrated(output_root: Path) -> None:
    app = build_app(output_root, m_per_px=0.05)
    async with TestClient(TestServer(app)) as c:
        data = await (await c.get("/api/stats")).json()
    assert data["speed_unit"] == "mph"


async def test_gallery_has_stats_nav(client: TestClient) -> None:
    html = await (await client.get("/")).text()
    assert 'href="/stats"' in html
    assert 'href="/people"' in html


async def test_people_page_renders(client: TestClient) -> None:
    r = await client.get("/people")
    assert r.status == 200
    html = await r.text()
    assert "const STATS" in html  # embedded data for the people charts
    assert "renderPeople" in html


async def test_people_page_labels_fast_movers_not_joggers(tmp_path: Path) -> None:
    """The > 2.5 m/s person class is mostly near-pavement walkers under the
    single m/px factor (review E0.7), so the page calls it "fast movers"."""
    d = _mk_session(
        tmp_path, "session_a", [_track(1, cls="person"), _track(2, cls="person")], images=False
    )
    (d / "session_a_people.json").write_text(json.dumps(_people_json(6, 3, 1, 2)))
    async with TestClient(TestServer(build_app(tmp_path))) as c:
        html = await (await c.get("/people")).text()
    assert "fast movers (3)" in html
    assert "joggers (3)" not in html
    assert '["fast movers",k.joggers]' in html


async def test_people_moved_off_stats_page(client: TestClient) -> None:
    """The People charts now live on /people; /stats should link out to them
    rather than carry the block itself."""
    html = await (await client.get("/stats")).text()
    assert "renderPeople" not in html
    assert 'href="/people"' in html


# ----------------------------------------------------------------------
# People (person-track aggregates).


def test_people_block_aggregates_person_tracks(tmp_path: Path) -> None:
    """Person tracks feed the people block (counts, direction split,
    heatmap, dwell) and stay OUT of the vehicle journey totals."""
    from dataclasses import replace

    tracks = [
        # 2026-05-26 is a Tuesday.
        replace(_track(1, hhmmss="09:05:00", cls="person"), duration_visible=5.0),
        replace(
            _track(2, hhmmss="09:20:00", direction="right to left", cls="person"),
            duration_visible=12.0,
        ),
        replace(
            _track(3, hhmmss="18:00:00", direction="right to left", cls="person"),
            duration_visible=70.0,
        ),
        _track(4, hhmmss="09:00:00", cls="car"),
    ]
    _mk_session(tmp_path, "session_p", tracks)

    s = build_stats(tmp_path)

    assert s.overall["total_journeys"] == 1  # people excluded from car totals
    p = s.people
    assert p["total"] == 3
    assert p["n_days"] == 1
    assert p["per_day_mean"] == 3.0
    assert p["pct_l2r"] == 33
    assert p["pct_r2l"] == 67
    assert p["busiest_hour"] == {"hour": 9, "total": 2}
    assert p["dow"]["Tue"] == {"l2r": 1, "r2l": 2, "total": 3}
    assert p["heatmap"][1][9] == 2  # Tue 09:00 bucket
    assert p["heatmap"][1][18] == 1
    assert p["dwell"]["median_s"] == 12.0
    assert p["dwell"]["p90_s"] == 70.0
    hist = p["dwell"]["hist"]
    assert hist[0]["n"] == 1  # 5s  -> [0, 10)
    assert hist[1]["n"] == 1  # 12s -> [10, 20)
    assert hist[-1]["lo"] == 60.0  # open-ended 60+ bucket
    assert hist[-1]["hi"] is None
    assert hist[-1]["n"] == 1  # 70s


def test_class_suspect_tracks_excluded_from_people_and_cars(tmp_path: Path) -> None:
    """The runtime's kinematics guardrail (car-shaped "person" bboxes)
    keeps flagged tracks out of both the people block and car totals."""
    from dataclasses import replace

    tracks = [
        replace(_track(1, cls="person"), class_suspect=True),  # flagged
        _track(2, cls="person"),
        _track(3, cls="car"),
    ]
    _mk_session(tmp_path, "session_s", tracks)

    s = build_stats(tmp_path)

    assert s.people["total"] == 1  # suspect excluded
    assert s.overall["total_journeys"] == 1  # and not re-counted as a car


def test_people_block_empty_without_person_tracks(tmp_path: Path) -> None:
    _mk_session(tmp_path, "session_c", [_track(1, cls="car")])

    s = build_stats(tmp_path)

    assert s.people["total"] == 0
    assert s.people["dwell"]["hist"] == []
    assert s.people["busiest_hour"] is None


def _people_json(walkers: int, joggers: int, cyclists: int, dog_walkers: int) -> dict:
    n = walkers + joggers + cyclists
    return {
        "session": "x",
        "params": {"m_per_px": 0.05, "jogger_min_m_s": 2.5, "min_overlap_s": 3.0},
        "summary": {
            "n_person_tracks": n,
            "walkers": walkers,
            "joggers": joggers,
            "cyclists": cyclists,
            "dog_walkers": dog_walkers,
            "n_dog_tracks": dog_walkers,
            "n_dogs_paired": dog_walkers,
            "n_bicycle_tracks": cyclists,
            "n_bicycles_paired": cyclists,
        },
        "people": [],
    }


def test_people_kinds_roll_up_across_sessions(tmp_path: Path) -> None:
    """_people.json summaries sum into people["kinds"] with percentages;
    sessions without the sidecar contribute nothing (not an error)."""
    d1 = _mk_session(tmp_path, "session_a", [_track(1, cls="person")])
    (d1 / "session_a_people.json").write_text(json.dumps(_people_json(6, 3, 1, 2)))
    d2 = _mk_session(tmp_path, "session_b", [_track(2, cls="person")])
    (d2 / "session_b_people.json").write_text(json.dumps(_people_json(4, 1, 0, 0)))
    _mk_session(tmp_path, "session_c", [_track(3, cls="person")])  # no sidecar

    k = build_stats(tmp_path).people["kinds"]

    assert k["classified"] == 15
    assert k["walkers"] == 10 and k["joggers"] == 4 and k["cyclists"] == 1
    assert k["dog_walks"] == 2
    assert k["pct_walkers"] == 67 and k["pct_joggers"] == 27 and k["pct_cyclists"] == 7
    # Sidecars without a "walks" key (pre-dedup) fall back to 1:1 tracks.
    assert k["walks"] == 15


def test_people_kinds_zero_without_sidecars(tmp_path: Path) -> None:
    _mk_session(tmp_path, "session_p", [_track(1, cls="person")])

    k = build_stats(tmp_path).people["kinds"]

    assert k["classified"] == 0
    assert k["pct_walkers"] == 0  # no division by zero


def _person_row(
    tid: int,
    date: str,
    hhmm: str,
    *,
    kind: str = "walker",
    dog: bool = False,
    direction: str = "left to right",
    rt: int | None = None,
    start_unix: float = 0.0,
) -> dict:
    return {
        "track_id": tid,
        "walk_id": tid,
        "time_start": f"{date}T{hhmm}:00+01:00",
        "time_start_unix": start_unix,
        "time_end_unix": start_unix + 20.0,
        "direction": direction,
        "num_detections": 50,
        "kind": kind,
        "dog_walker": dog,
        "round_trip_id": rt,
    }


def _mk_people_session(
    root: Path, name: str, rows: list[dict], *, chance: int | None = None
) -> None:
    d = _mk_session(root, name, [_track(1, cls="person")])
    doc = _people_json(len(rows), 0, 0, 0)
    doc["people"] = rows
    if chance is not None:
        doc["summary"]["round_trips_chance"] = chance
    (d / f"{name}_people.json").write_text(json.dumps(doc))


def test_round_trips_pool_with_away_median(tmp_path: Path) -> None:
    """Paired rows (shared round_trip_id) count once, and the away time
    is the gap between the outbound walk's end and the return's start."""
    _mk_people_session(
        tmp_path,
        "session_rt",
        [
            _person_row(1, "2026-07-01", "08:00", rt=1, start_unix=1000.0),
            _person_row(
                2, "2026-07-01", "08:10", rt=1, direction="right to left", start_unix=1620.0
            ),
        ],
    )
    k = build_stats(tmp_path).people["kinds"]
    assert k["round_trips"] == 1
    assert k["away_min_median"] == 10.0  # (1620 - 1020) / 60
    assert k["round_trips_est"] is None  # no chance control in the sidecar


def test_round_trips_chance_corrected_estimate(tmp_path: Path) -> None:
    """When sidecars carry the time-shift control, the likely-genuine
    count is raw pairs minus the chance floor (clamped at zero)."""
    _mk_people_session(
        tmp_path,
        "session_rt2",
        [
            _person_row(1, "2026-07-01", "08:00", rt=1, start_unix=1000.0),
            _person_row(
                2, "2026-07-01", "08:10", rt=1, direction="right to left", start_unix=1620.0
            ),
        ],
        chance=1,
    )
    k = build_stats(tmp_path).people["kinds"]
    assert k["round_trips"] == 1
    assert k["round_trips_est"] == 0


def test_habitual_dog_walk_slot(tmp_path: Path) -> None:
    """Dog walks recurring near one time across >=3 dates form a slot;
    a one-off at another time does not."""
    _mk_people_session(
        tmp_path,
        "session_h",
        [
            _person_row(1, "2026-07-01", "07:50", dog=True, start_unix=1.0),
            _person_row(2, "2026-07-02", "07:55", dog=True, start_unix=100.0),
            _person_row(3, "2026-07-03", "08:00", dog=True, start_unix=200.0),
            _person_row(4, "2026-07-03", "15:00", dog=True, start_unix=300.0),
        ],
    )
    hab = build_stats(tmp_path).people["habitual"]
    assert len(hab) == 1
    s = hab[0]
    assert s["kind"] == "dog walk" and s["dkey"] == "l2r"
    assert s["time"] == "07:55"  # median of 07:50 / 07:55 / 08:00
    assert s["days_seen"] == 3 and s["days_covered"] == 3
    assert s["n_walks"] == 3


def test_habitual_needs_min_days(tmp_path: Path) -> None:
    _mk_people_session(
        tmp_path,
        "session_h2",
        [
            _person_row(1, "2026-07-01", "07:50", dog=True, start_unix=1.0),
            _person_row(2, "2026-07-02", "07:55", dog=True, start_unix=100.0),
        ],
    )
    assert build_stats(tmp_path).people["habitual"] == []


def test_habitual_rejects_traffic_waves(tmp_path: Path) -> None:
    """A window averaging >1.6 walks/day is a rush-hour wave, not an
    individual habit -- consumed without producing a slot."""
    rows = []
    tid = 0
    for day in ("2026-07-01", "2026-07-02", "2026-07-03"):
        for hhmm in ("08:00", "08:10", "08:20"):  # 3 joggers/day, same window
            tid += 1
            rows.append(_person_row(tid, day, hhmm, kind="jogger", start_unix=float(tid * 1000)))
    _mk_people_session(tmp_path, "session_h4", rows)
    assert build_stats(tmp_path).people["habitual"] == []


def test_habitual_skips_plain_walkers(tmp_path: Path) -> None:
    """Walkers are too dense to mine -- same-time walks on many dates
    still produce no slot (they aren't fed to the miner at all)."""
    rows = [_person_row(i, f"2026-07-{i:02d}", "07:50", start_unix=float(i)) for i in range(1, 6)]
    _mk_people_session(tmp_path, "session_h3", rows)
    assert build_stats(tmp_path).people["habitual"] == []


async def test_api_stats_includes_people(client: TestClient) -> None:
    data = await (await client.get("/api/stats")).json()
    assert "people" in data
    assert {"total", "dow", "heatmap", "dwell", "habitual"} <= data["people"].keys()


# ----------------------------------------------------------------------
# Remembering each session's contribution.
#
# build_stats keeps a session's tally until one of that session's files
# changes. The page must be exactly what one pass over every record would
# give, and a change to any input must show on the next build.


@pytest.fixture
def session_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the sessions build_stats actually read, in order."""
    from streettracker.web import stats_tally

    reads: list[str] = []
    real = stats_tally._tally_session

    def counting(session_dir: Path):  # type: ignore[no-untyped-def]
        reads.append(session_dir.name)
        return real(session_dir)

    monkeypatch.setattr(stats_tally, "_tally_session", counting)
    return reads


def _two_sessions(root: Path) -> tuple[Path, Path]:
    a = _mk_session(
        root,
        "session_20260526_090000",
        [_track(1, speed=120.0), _track(2, direction="right to left", speed=90.0)],
        dvsa={"labels": {"AB12CDE": {"make": "FORD", "model": "FOCUS", "track_ids": [1]}}},
    )
    b = _mk_session(
        root,
        "session_20260527_090000",
        [_track(1, date="2026-05-27", speed=110.0), _track(2, date="2026-05-27", cls="person")],
    )
    return a, b


def _later(path: Path) -> None:
    """Move a file's modification time forward, as a later write would."""
    import os

    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))


def test_unchanged_sessions_are_read_once(tmp_path: Path, session_reads: list[str]) -> None:
    _two_sessions(tmp_path)
    first = build_stats(tmp_path).to_json_dict()
    assert session_reads == ["session_20260526_090000", "session_20260527_090000"]

    again = build_stats(tmp_path).to_json_dict()
    assert again == first
    assert len(session_reads) == 2  # nothing read again


def test_speed_calibration_does_not_reread_sessions(
    tmp_path: Path, session_reads: list[str]
) -> None:
    _two_sessions(tmp_path)
    pxs = build_stats(tmp_path)
    mph = build_stats(tmp_path, m_per_px=0.05)
    assert len(session_reads) == 2
    assert pxs.speed_unit == "px/s" and mph.speed_unit == "mph"
    assert mph.speed["avg_all"] == pytest.approx(pxs.speed["avg_all"] * 0.05 * MPH_PER_M_S, abs=0.1)


def test_only_the_changed_session_is_read_again(tmp_path: Path, session_reads: list[str]) -> None:
    a, _b = _two_sessions(tmp_path)
    assert build_stats(tmp_path).overall["total_journeys"] == 3
    session_reads.clear()

    (a / f"{a.name}_data.json").write_text(json.dumps([asdict(_track(1, speed=120.0))]))
    assert build_stats(tmp_path).overall["total_journeys"] == 2
    assert session_reads == [a.name]


@pytest.mark.parametrize(
    "suffix",
    [
        "_data.json",
        "_dvsa_labels.json",
        "_bodytype_by_track.json",
        "_colour_by_track.json",
        "_people.json",
    ],
)
def test_each_input_file_is_watched(tmp_path: Path, session_reads: list[str], suffix: str) -> None:
    """Touching any file a session's tally is computed from re-reads that
    session, and no other."""
    a, _b = _two_sessions(tmp_path)
    for name in ("_bodytype_by_track.json", "_colour_by_track.json"):
        (a / f"{a.name}{name}").write_text(json.dumps({"tracks": []}))
    (a / f"{a.name}_people.json").write_text(json.dumps({"summary": {}, "people": []}))
    build_stats(tmp_path)
    session_reads.clear()

    _later(a / f"{a.name}{suffix}")
    build_stats(tmp_path)
    assert session_reads == [a.name]


def test_a_sidecar_appearing_or_disappearing_is_noticed(
    tmp_path: Path, session_reads: list[str]
) -> None:
    a, _b = _two_sessions(tmp_path)
    assert dict(build_stats(tmp_path).colours) == {"unknown": 3}

    _colour_sidecar(a, {2: "red"})
    assert dict(build_stats(tmp_path).colours) == {"unknown": 2, "red": 1}

    (a / f"{a.name}_colour_by_track.json").unlink()
    session_reads.clear()
    assert dict(build_stats(tmp_path).colours) == {"unknown": 3}
    assert session_reads == [a.name]


def test_sessions_can_come_and_go(tmp_path: Path, session_reads: list[str]) -> None:
    _a, b = _two_sessions(tmp_path)
    assert build_stats(tmp_path).overall["n_sessions"] == 2
    session_reads.clear()

    _mk_session(tmp_path, "session_20260528_090000", [_track(1, date="2026-05-28")])
    s = build_stats(tmp_path)
    assert (s.overall["n_sessions"], s.overall["total_journeys"]) == (3, 4)
    assert session_reads == ["session_20260528_090000"]

    (b / f"{b.name}_data.json").unlink()  # no longer a session
    s = build_stats(tmp_path)
    assert (s.overall["n_sessions"], s.overall["total_journeys"]) == (2, 3)
    assert s.people["total"] == 0
    assert len(session_reads) == 1  # dropping a session reads nothing


def test_a_result_can_be_changed_without_touching_what_is_remembered(tmp_path: Path) -> None:
    """Each build returns its own lists and dicts. A caller that edits one
    must not corrupt the tallies the next build is made from."""
    _two_sessions(tmp_path)
    first = build_stats(tmp_path)
    expected = build_stats(tmp_path).to_json_dict()

    first.daily.clear()
    first.dow["Tue"]["total"] = 999
    first.heatmap[1][9] = 999
    first.by_day_15min.clear()
    first.colours.append(["purple", 5])
    first.speed["fastest"].clear()
    first.people["dow"]["Wed"]["total"] = 999
    first.people["heatmap"][2][9] = 999
    first.people["kinds"]["walkers"] = 999
    first.overall["total_journeys"] = 999

    assert build_stats(tmp_path).to_json_dict() == expected


def test_the_fastest_board_spans_sessions_with_ties_in_record_order(tmp_path: Path) -> None:
    """Each session keeps only its own top eight, which must still give the
    overall top eight, with equal speeds in session-then-record order."""
    _mk_session(
        tmp_path,
        "session_a",
        [_track(i, speed=float(100 + i % 3), hhmmss=f"09:{i:02d}:00") for i in range(1, 13)],
    )
    _mk_session(
        tmp_path,
        "session_b",
        [_track(i, speed=float(100 + i % 3), hhmmss=f"10:{i:02d}:00") for i in range(1, 13)],
    )
    fastest = build_stats(tmp_path).speed["fastest"]
    # Speed 102 belongs to track ids 2, 5, 8, 11 in each session: all eight
    # places, session_a's first.
    assert [(f["session"], f["track_id"]) for f in fastest] == [
        ("session_a", 2),
        ("session_a", 5),
        ("session_a", 8),
        ("session_a", 11),
        ("session_b", 2),
        ("session_b", 5),
        ("session_b", 8),
        ("session_b", 11),
    ]


def _random_records(seed: int, n: int) -> list[TrackRecord]:
    import random

    rng = random.Random(seed)
    directions = ["left to right", "right to left", "left to right", "unknown"]
    records = []
    for tid in range(1, n + 1):
        hour, minute, second = rng.randrange(6, 22), rng.randrange(60), rng.randrange(60)
        records.append(
            _track(
                tid,
                date=f"2026-06-{rng.randrange(1, 15):02d}",
                hhmmss=f"{hour:02d}:{minute:02d}:{second:02d}",
                direction=rng.choice(directions),
                # Few distinct speeds, so the fastest board is decided by ties
                # and the means are sums of many repeated floats.
                speed=rng.choice([0.0, 37.5, 80.1, 80.1, 120.3, 150.7, 150.7]),
                ndet=rng.choice([3, 8, 20]),
                cls=rng.choice(["car", "car", "car", "person"]),
            )
        )
    return records


def test_merging_leaves_no_field_out(tmp_path: Path) -> None:
    """The next test compares one merged page with another, so it can't see a
    field that ``merge`` forgets: it is missing from both. Here the session
    has something for every field, and an empty tally takes all of it."""
    d = _mk_session(
        tmp_path,
        "session_20260701_080000",
        [
            _track(1, date="2026-07-01", hhmmss="08:10:00", direction="left to right"),
            _track(2, date="2026-07-01", hhmmss="09:20:00", direction="right to left"),
            _track(3, date="2026-07-01", hhmmss="08:00:00", cls="person"),
            _track(4, date="2026-07-01", hhmmss="08:12:00", cls="person"),
        ],
        dvsa={
            "labels": {
                "AB12CDE": {
                    "make": "FORD",
                    "model": "FOCUS",
                    "year": 2012,
                    "primary_colour": "Blue",
                    "track_ids": [1],
                }
            }
        },
        images=False,
    )
    walk = {"dog": True, "rt": 3}  # out and back with a dog
    people = _people_json(2, 0, 0, 2)
    people["summary"]["round_trips_chance"] = 1
    people["people"] = [
        _person_row(3, "2026-07-01", "08:00", start_unix=1000.0, **walk),
        _person_row(4, "2026-07-01", "08:12", direction="right to left", start_unix=1720.0, **walk),
    ]
    (d / f"{d.name}_people.json").write_text(json.dumps(people))

    tally, empty, merged = session_tally(d), Tally(), Tally()
    merged.merge(tally)
    for name in (f.name for f in fields(Tally)):
        assert getattr(tally, name) != getattr(empty, name), f"nothing to merge in {name}"
        assert getattr(merged, name) == getattr(tally, name), name


@pytest.mark.parametrize("seed", range(6))
def test_splitting_records_across_sessions_changes_nothing(tmp_path: Path, seed: int) -> None:
    """The same records in the same order give the same page, however they are
    divided into sessions. This is the property the per-session tallies rest
    on: adding them up in session order is one pass over every record."""
    records = _random_records(seed, 400)
    one = tmp_path / "one"
    _mk_session(one, "session_all", records, images=False)
    many = tmp_path / "many"
    cuts = [0, 57, 58, 230, 400]  # uneven on purpose, one session a single record
    for i, (lo, hi) in enumerate(zip(cuts, cuts[1:], strict=False)):
        _mk_session(many, f"session_part{i}", records[lo:hi], images=False)

    whole = build_stats(one).to_json_dict()
    split = build_stats(many).to_json_dict()

    assert whole["overall"].pop("n_sessions") == 1
    assert split["overall"].pop("n_sessions") == 4
    # The fastest board names the session each car is in; everything else
    # about it (which cars, in which order) must match.
    for stats in (whole, split):
        for row in stats["speed"]["fastest"]:
            del row["session"]
    assert split == whole
