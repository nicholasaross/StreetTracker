"""What recurs at the same time of day, for the ``/stats`` page.

Two miners, both of the street and not of any person or car:

* :func:`habitual_slots` -- time-of-day windows in which dog walks, joggers or
  cyclists recur across >= 3 distinct dates. The walks and their round trips
  (out-and-back pairs) come from ``analysis/people.py``; pairing is same-day
  only and the patterns carry no identity.
* :func:`infer_schedules` -- the classes at the gym at the end of the road,
  read from the waves of cars arriving and leaving.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any

from streettracker.web.stats_tally import DOW

# Recurring walk patterns: time-of-day clustering of walks per
# (category, direction). Only the sparse, distinctive categories are
# mined -- dog walks / joggers / cyclists; plain walkers are far too
# dense for a time slot to mean anything. A slot is a
# _HABITUAL_WINDOW_MIN-wide window hit on >= _HABITUAL_MIN_DAYS distinct
# dates AND averaging <= _HABITUAL_MAX_WALKS_PER_DAY walks per day seen
# -- the density guard separates "a single recurring walk" from a
# rush-hour wave (first render without it: all 8 slots were jogger
# waves of 150-300 walks hit ~50/55 days, drowning the dog walks).
# These are aggregate statistics about the street ("dog walks recur
# ~07:50"), NOT per-person records -- nothing links a walk on one day
# to a walk on another.
_HABITUAL_WINDOW_MIN = 40
_HABITUAL_MIN_DAYS = 3
_HABITUAL_MAX_SLOTS = 8
_HABITUAL_MAX_WALKS_PER_DAY = 1.6

# YMCA class-schedule inference (identity-free). A gym class/session starting
# ~T shows up as a recurring wave of ARRIVALS (R->L, toward the gym) clustered
# around T, followed by a wave of DEPARTURES (L->R) after the typical stay. We
# mine, per weekday, arrival waves that (a) rise well above that weekday's
# baseline flow and (b) recur across many same-weekday dates -- then read the
# typical stay from the departure lag with the strongest excess. A street-level
# pattern, not per-vehicle: works for the unread majority. Residents/staff are a
# tiny fraction of the thousands of daily arrivals, so they don't move the waves.
_SCHED_BIN_MIN = 5  # histogram resolution
_SCHED_ACTIVE = (72, 252)  # 06:00-21:00, in 5-min bins
# A 15-min arrival window must exceed this many times the weekday's median
# 5-min arrival count to count as a wave (~1.7x the expected 3-bin baseline).
_SCHED_ARR_FACTOR = 5.0
_SCHED_MIN_DATES = 4  # must recur on this many distinct same-weekday dates
_SCHED_MERGE_BINS = 6  # collapse waves within 30 min, keep the strongest
_SCHED_MAX_PER_DAY = 8
_SCHED_LAGS = (45, 60, 75, 90, 120)  # candidate stay/class lengths (min)


def habitual_slots(
    points: dict[tuple[str, str], list[tuple[str, int, float | None]]],
    *,
    window_min: int = _HABITUAL_WINDOW_MIN,
    min_days: int = _HABITUAL_MIN_DAYS,
    max_slots: int = _HABITUAL_MAX_SLOTS,
) -> list[dict[str, Any]]:
    """Mine recurring time-of-day walk slots.

    ``points`` maps ``(category, dkey)`` to ``(date, minute-of-day,
    away_minutes|None)`` tuples, one per walk. Greedy per key: slide a
    ``window_min``-wide window over the minute-sorted points (O(n) with
    a date counter), take the window covering the most distinct dates,
    keep it as a slot if that's >= ``min_days`` AND it averages <=
    ``_HABITUAL_MAX_WALKS_PER_DAY`` walks per day seen (denser windows
    are traffic waves, not an individual's habit -- consumed but not
    reported), remove its points and repeat. Slots report the median
    minute, days seen vs the category's total distinct dates, and the
    median away-time of any round trips that started in the slot.
    """
    cat_days: dict[str, set[str]] = defaultdict(set)
    for (cat, _), pts in points.items():
        cat_days[cat].update(d for d, _, _ in pts)

    slots: list[dict[str, Any]] = []
    for (cat, dkey), pts in points.items():
        remaining = sorted(pts, key=lambda p: p[1])
        while remaining:
            cnt: Counter[str] = Counter()
            j = 0
            best_days, best_ij = 0, (0, 0)
            for i in range(len(remaining)):
                if i > 0:
                    d0 = remaining[i - 1][0]
                    cnt[d0] -= 1
                    if not cnt[d0]:
                        del cnt[d0]
                while j < len(remaining) and remaining[j][1] < remaining[i][1] + window_min:
                    cnt[remaining[j][0]] += 1
                    j += 1
                if (len(cnt), j - i) > (best_days, best_ij[1] - best_ij[0]):
                    best_days, best_ij = len(cnt), (i, j)
            if best_days < min_days:
                break
            window = remaining[best_ij[0] : best_ij[1]]
            remaining = remaining[: best_ij[0]] + remaining[best_ij[1] :]
            if len(window) / best_days > _HABITUAL_MAX_WALKS_PER_DAY:
                continue  # a wave, not a habit -- consume and move on
            minutes = sorted(m for _, m, _ in window)
            med = minutes[len(minutes) // 2]
            aways = sorted(a for _, _, a in window if a is not None)
            slots.append(
                {
                    "kind": cat,
                    "dkey": dkey,
                    "time": f"{med // 60:02d}:{med % 60:02d}",
                    "days_seen": best_days,
                    "days_covered": len(cat_days[cat]),
                    "n_walks": len(window),
                    "away_min_median": round(aways[len(aways) // 2], 1) if aways else None,
                }
            )
    # Rank by regularity (fraction of the category's covered days), not raw
    # day count -- dog walks only have data since the dog class went live,
    # so absolute days_seen would bury them under longer-covered categories.
    slots.sort(
        key=lambda s: (
            -s["days_seen"] / max(1, s["days_covered"]),
            -s["days_seen"],
            s["time"],
        )
    )
    return slots[:max_slots]


def _bin5(points: list[tuple[str, int]]) -> tuple[list[int], list[set[str]]]:
    """5-min histogram of ``(date, minute-of-day)`` points: per-bin counts and
    the set of distinct dates contributing to each bin."""
    nb = 1440 // _SCHED_BIN_MIN
    counts = [0] * nb
    dates: list[set[str]] = [set() for _ in range(nb)]
    for d, m in points:
        b = m // _SCHED_BIN_MIN
        counts[b] += 1
        dates[b].add(d)
    return counts, dates


def infer_schedules(
    arrivals: dict[int, list[tuple[str, int]]],
    departures: dict[int, list[tuple[str, int]]],
) -> list[dict[str, Any]]:
    """Infer the YMCA class/session schedule from aggregate traffic waves.

    ``arrivals`` / ``departures`` map a weekday (0=Mon) to ``(date,
    minute-of-day)`` points -- arrivals are R->L (toward the gym), departures
    L->R. Per weekday we find arrival waves that rise above that weekday's
    baseline and recur across ``_SCHED_MIN_DATES`` distinct dates, then read the
    typical stay from the departure lag (in ``_SCHED_LAGS``) with the strongest
    excess over baseline. Rows carry the arrival time, an estimated stay +
    leave time, the typical wave size, and how many of the weekday's dates it
    appeared on -- ranked by size. See the module constants for thresholds.
    """
    lo, hi = _SCHED_ACTIVE
    out: list[dict[str, Any]] = []
    for wd in range(7):
        apts = arrivals.get(wd, [])
        n_dates_wd = len({d for d, _ in apts})
        if n_dates_wd < _SCHED_MIN_DATES:
            continue
        ah, ad = _bin5(apts)
        dh, _dd = _bin5(departures.get(wd, []))
        active_counts = [ah[b] for b in range(lo, hi)]
        abase = statistics.median(active_counts) or 1.0
        dbase = statistics.median([dh[b] for b in range(lo, hi)]) or 1.0

        cand: list[tuple[int, int, int, int | None, int]] = []
        for b in range(lo + 1, hi - 1):
            awin = ah[b - 1] + ah[b] + ah[b + 1]  # 15-min arrivals
            if awin < abase * _SCHED_ARR_FACTOR:
                continue
            if ah[b] < max(ah[b - 2 : b + 3]):  # must be the local peak
                continue
            wave_dates = ad[b - 1] | ad[b] | ad[b + 1]
            if len(wave_dates) < _SCHED_MIN_DATES:
                continue
            # Typical stay: the departure lag with the strongest 15-min excess.
            best_lag: int | None = None
            best_exc = 0
            for lag in _SCHED_LAGS:
                c = b + lag // _SCHED_BIN_MIN
                if c + 1 >= len(dh):
                    continue
                dwin = dh[c - 1] + dh[c] + dh[c + 1]
                exc = int(dwin - dbase * 3)
                if best_lag is None or exc > best_exc:
                    best_lag, best_exc = lag, exc
            cand.append((b, awin, len(wave_dates), best_lag if best_exc > 0 else None, best_exc))

        # Collapse waves within _SCHED_MERGE_BINS, keeping the largest.
        cand.sort(key=lambda s: -s[1])
        kept: list[tuple[int, int, int, int | None, int]] = []
        for s in cand:
            if all(abs(s[0] - k[0]) > _SCHED_MERGE_BINS for k in kept):
                kept.append(s)

        for b, awin, n_dates, stay, _dep_exc in kept[:_SCHED_MAX_PER_DAY]:
            t = b * _SCHED_BIN_MIN
            per_occurrence = round(awin / max(1, n_dates), 1)
            regularity = n_dates / n_dates_wd
            if awin >= abase * 8 and regularity >= 0.7 and stay is not None:
                conf = "high"
            elif regularity >= 0.5 and stay is not None:
                conf = "medium"
            else:
                conf = "low"
            leave = (t + stay) if stay is not None else None
            out.append(
                {
                    "wd": wd,
                    "weekday": DOW[wd],
                    "arrive": f"{t // 60:02d}:{t % 60:02d}",
                    "stay_min": stay,
                    "leave": (f"{leave // 60:02d}:{leave % 60:02d}") if leave is not None else None,
                    "cars_per_time": per_occurrence,
                    "days_seen": n_dates,
                    "days_covered": n_dates_wd,
                    "confidence": conf,
                }
            )
    out.sort(key=lambda s: (s["wd"], s["arrive"]))
    return out
