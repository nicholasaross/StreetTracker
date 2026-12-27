"""Traffic summary statistics for the showcase site.

Computes volume + temporal patterns over **all vehicle tracks** (every
``class_name == "car"`` record), across every session that has a ``data.json``
-- a wider net than the gallery, which only shows the plated subset. (Pruned
JSON-only sessions still carry ``data.json``, so the stats reach further back
than the images do.)

The same pass also aggregates **person tracks** (``class_name == "person"``)
into the ``people`` block: walk counts, direction split, weekday x hour
heatmap, and a time-in-view (dwell) distribution. One person track ~= one
walk past, with the same BotSORT-split caveat as cars; a bicycle rider
detects as a person. Where a session carries ``{session}_people.json``
(``streettracker people``), its summary rolls into ``people["kinds"]`` —
walker/jogger/cyclist counts + dog walks. Cyclist classification needs
bicycle tracks (live since 2026-06-13) and dog pairing needs dog tracks
(live since 2026-07-07); earlier sessions contribute zeros there, and
their jogger counts include unfiltered riders.

One car ``TrackRecord`` is treated as one "journey"/pass. BotSORT can split a
single pass into two tracks, so counts are approximate -- surfaced as a caveat
in the UI.

This module holds the page's read model (:class:`Stats`) and puts it together
(:func:`build_stats`) from three others:

* :mod:`~streettracker.web.stats_tally` -- what each session adds;
* :mod:`~streettracker.web.stats_patterns` -- the walks and the waves of
  traffic that recur at the same time of day;
* :mod:`~streettracker.web.stats_speeds` -- the speeds, the rankings by make
  and colour, and the fastest cars.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from streettracker.analysis.alpr.gate import plate_gate
from streettracker.web.aggregate import discover_sessions
from streettracker.web.stats_patterns import habitual_slots, infer_schedules
from streettracker.web.stats_speeds import (
    display_speed,
    fastest_cars,
    speed_factor,
    speed_hist,
    speed_ranking,
)
from streettracker.web.stats_tally import DOW, Tally, session_tally
from streettracker.web.uk_makes import make_benchmark

N_TOP_MAKES = 12
N_TOP_COLOURS = 10
# Dwell (time-in-view) histogram: 10s buckets up to 60s, then one open
# "60s+" bucket -- median walks sit ~12s on this scene, so six closed
# buckets cover the bulk without flattening the chart.
_DWELL_BUCKET_S = 10.0
_DWELL_MAX_BUCKETS = 6


@dataclass(slots=True)
class Stats:
    """The traffic-stats read model rendered by the ``/stats`` page."""

    overall: dict[str, Any]
    daily: list[dict[str, Any]]
    dow: dict[str, dict[str, int]]
    by_day_15min: dict[str, list[dict[str, int]]]
    heatmap: list[list[int]]  # [weekday 0-6][hour 0-23]
    speed: dict[str, Any]
    makes: list[list[Any]]  # [[make, n_distinct_cars], ...]
    # Top makes vs the UK (DfT licensed cars, age-matched to the street's
    # registration years); see web/uk_makes.make_benchmark. None without data.
    makes_benchmark: dict[str, Any] | None
    colours: list[list[Any]]  # [[colour, n_journeys], ...]
    bodytypes: list[list[Any]]  # [[body_type, n_journeys], ...]; DVSA-derived + CNN fallback
    fastest_makes: list[dict[str, Any]]  # makes ranked by mean speed; see speed_ranking
    fastest_colours: list[dict[str, Any]]  # colours ranked by mean speed
    people: dict[str, Any]  # person-track aggregates; see _empty_people()
    schedules: list[dict[str, Any]]  # inferred YMCA class/session waves; infer_schedules
    speed_unit: str  # "mph" | "px/s"

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def _empty_people() -> dict[str, Any]:
    return {
        "total": 0,
        "n_days": 0,
        "per_day_mean": 0,
        "pct_l2r": 0,
        "pct_r2l": 0,
        "busiest_hour": None,
        "dow": {d: {"l2r": 0, "r2l": 0, "total": 0} for d in DOW},
        "heatmap": [[0] * 24 for _ in range(7)],
        "dwell": {"hist": [], "median_s": 0, "p90_s": 0},
        "kinds": _empty_kinds(),
        "habitual": [],  # recurring time-of-day walk slots; see habitual_slots
    }


def _empty_kinds() -> dict[str, Any]:
    return {
        "walkers": 0,
        "joggers": 0,
        "cyclists": 0,
        "dog_walks": 0,
        "classified": 0,  # person tracks covered by a _people.json
        "walks": 0,  # distinct walks after BotSORT-split merging
        "pct_walkers": 0,
        "pct_joggers": 0,
        "pct_cyclists": 0,
        "round_trips": 0,  # raw out-and-back pairs (same-day candidates)
        "round_trips_est": None,  # chance-corrected likely-genuine count
        "away_min_median": None,  # median minutes away across those pairs
    }


def _dwell_stats(durations: list[float]) -> dict[str, Any]:
    """Time-in-view distribution: 10s buckets, open-ended past 60s."""
    if not durations:
        return {"hist": [], "median_s": 0, "p90_s": 0}
    ds = sorted(durations)
    median = ds[len(ds) // 2]
    p90 = ds[min(len(ds) - 1, int(0.9 * len(ds)))]
    counts = [0] * (_DWELL_MAX_BUCKETS + 1)
    for v in durations:
        counts[min(int(v // _DWELL_BUCKET_S), _DWELL_MAX_BUCKETS)] += 1
    hist = [
        {
            "lo": i * _DWELL_BUCKET_S,
            "hi": None if i == _DWELL_MAX_BUCKETS else (i + 1) * _DWELL_BUCKET_S,
            "n": c,
        }
        for i, c in enumerate(counts)
    ]
    return {"hist": hist, "median_s": round(median, 1), "p90_s": round(p90, 1)}


def _empty_stats(unit: str) -> Stats:
    return Stats(
        overall={
            "total_journeys": 0,
            "n_sessions": 0,
            "n_days": 0,
            "date_from": None,
            "date_to": None,
            "pct_l2r": 0,
            "pct_r2l": 0,
            "busiest_date": None,
            "busiest_hour": None,
            "peak_quarter": None,
            "per_day_mean": 0,
        },
        daily=[],
        dow={d: {"l2r": 0, "r2l": 0, "total": 0} for d in DOW},
        by_day_15min={},
        heatmap=[[0] * 24 for _ in range(7)],
        speed={"hist": [], "avg_all": 0, "avg_l2r": 0, "avg_r2l": 0, "unit": unit, "fastest": []},
        makes=[],
        makes_benchmark=None,
        colours=[],
        bodytypes=[],
        fastest_makes=[],
        fastest_colours=[],
        people=_empty_people(),
        schedules=[],
        speed_unit=unit,
    )


def _overall(tally: Tally, n_sessions: int) -> dict[str, Any]:
    daily, dates = tally.daily, tally.dates
    n_days = len(dates)
    sum_l2r = sum(c["l2r"] for c in daily.values())
    sum_r2l = sum(c["r2l"] for c in daily.values())
    directed = sum_l2r + sum_r2l

    busiest = max(daily.items(), key=lambda kv: kv[1]["total"], default=None)
    hour_totals, quarter_profile = tally.hour_totals, tally.quarter_profile
    bh = max(range(24), key=lambda h: hour_totals[h]) if tally.total else None
    pq = max(range(96), key=lambda q: quarter_profile[q]) if directed else None
    return {
        "total_journeys": tally.total,
        "n_sessions": n_sessions,
        "n_days": n_days,
        "date_from": min(dates) if dates else None,
        "date_to": max(dates) if dates else None,
        "pct_l2r": round(100 * sum_l2r / directed) if directed else 0,
        "pct_r2l": round(100 * sum_r2l / directed) if directed else 0,
        "busiest_date": ({"date": busiest[0], "total": busiest[1]["total"]} if busiest else None),
        "busiest_hour": ({"hour": bh, "total": hour_totals[bh]} if bh is not None else None),
        "peak_quarter": (
            {"start": _quarter_label(pq), "total": quarter_profile[pq]} if pq is not None else None
        ),
        "per_day_mean": round(tally.total / n_days, 1) if n_days else 0,
    }


def _people_block(tally: Tally) -> dict[str, Any]:
    kinds = {**_empty_kinds(), **tally.p_kinds}
    if kinds["classified"]:
        for k in ("walkers", "joggers", "cyclists"):
            kinds[f"pct_{k}"] = round(100 * kinds[k] / kinds["classified"])
    kinds["round_trips"] = tally.p_round_trips
    kinds["round_trips_est"] = (
        max(0, tally.p_round_trips - tally.p_rt_chance) if tally.p_rt_chance_known else None
    )
    away_gaps = sorted(tally.p_away_gaps)
    kinds["away_min_median"] = round(away_gaps[len(away_gaps) // 2], 1) if away_gaps else None

    p_dir, p_hour, p_total, p_dates = tally.p_dir, tally.p_hour, tally.p_total, tally.p_dates
    p_directed = p_dir["l2r"] + p_dir["r2l"]
    p_bh = max(range(24), key=lambda h: p_hour[h]) if p_total else None
    return {
        "total": p_total,
        "n_days": len(p_dates),
        "per_day_mean": round(p_total / len(p_dates), 1) if p_dates else 0,
        "pct_l2r": round(100 * p_dir["l2r"] / p_directed) if p_directed else 0,
        "pct_r2l": round(100 * p_dir["r2l"] / p_directed) if p_directed else 0,
        "busiest_hour": ({"hour": p_bh, "total": p_hour[p_bh]} if p_bh is not None else None),
        "dow": tally.p_dow,
        "heatmap": tally.p_heatmap,
        "dwell": _dwell_stats(tally.p_durations),
        "kinds": kinds,
        "habitual": habitual_slots(tally.p_habit),
    }


def build_stats(output_root: Path, *, m_per_px: float | None = None) -> Stats:
    """Aggregate traffic stats across all sessions under ``output_root``.

    Each session's contribution is computed once (:func:`session_tally`) and
    remembered until one of that session's files changes, so calling this
    again costs the changed sessions plus the merge. The first call in a
    process reads every session.
    """
    factor = speed_factor(m_per_px)
    unit = "mph" if factor is not None else "px/s"

    sessions = discover_sessions(output_root)
    if not sessions:
        return _empty_stats(unit)

    # A fresh tally every call: the remembered ones are only ever read.
    tally = Tally()
    for d in sessions:
        tally.merge(session_tally(d))

    all_speeds, speeds_l2r, speeds_r2l = tally.speeds_all, tally.speeds_l2r, tally.speeds_r2l
    speed = {
        "hist": speed_hist(all_speeds, factor),
        "avg_all": display_speed(sum(all_speeds) / len(all_speeds), factor) if all_speeds else 0,
        "avg_l2r": display_speed(sum(speeds_l2r) / len(speeds_l2r), factor) if speeds_l2r else 0,
        "avg_r2l": display_speed(sum(speeds_r2l) / len(speeds_r2l), factor) if speeds_r2l else 0,
        "unit": unit,
        "fastest": fastest_cars(output_root, tally.fastest, factor, unit, gate=plate_gate()),
    }

    makes_by_plate = tally.makes_by_plate
    makes = [[m, n] for m, n in Counter(makes_by_plate.values()).most_common(N_TOP_MAKES)]
    return Stats(
        overall=_overall(tally, len(sessions)),
        daily=[{"date": dt, **counts} for dt, counts in sorted(tally.daily.items())],
        dow=tally.dow,
        by_day_15min=tally.by_day_15,
        heatmap=tally.heatmap,
        speed=speed,
        makes=makes,
        makes_benchmark=make_benchmark(makes_by_plate, tally.years_by_plate, makes),
        colours=[[c, n] for c, n in tally.colours.most_common(N_TOP_COLOURS)],
        bodytypes=[[b, n] for b, n in tally.bodytypes.most_common()],
        fastest_makes=speed_ranking(tally.speeds_by_make, factor, unit),
        fastest_colours=speed_ranking(tally.speeds_by_colour, factor, unit),
        people=_people_block(tally),
        schedules=infer_schedules(tally.sched_arr, tally.sched_dep),
        speed_unit=unit,
    )


def _quarter_label(q: int) -> str:
    """Bucket index 0..95 -> 'HH:MM' start of the 15-min window."""
    minutes = q * 15
    return f"{minutes // 60:02d}:{minutes % 60:02d}"
