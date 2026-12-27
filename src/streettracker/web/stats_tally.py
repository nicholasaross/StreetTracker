"""What one session adds to the ``/stats`` page, and how the sessions add up.

:func:`session_tally` folds one session's files into a :class:`Tally` and
remembers it until one of them changes; :meth:`Tally.merge` adds the tallies
together. The page itself is :mod:`streettracker.web.stats`.

Everything is bucketed by ``time_start`` (the ISO-local string with the
camera's tz offset), **not** ``time_start_unix`` + the dev box's tz, so dates /
day-of-week / time-of-day reflect the camera's local clock regardless of where
this runs. A session that spans several calendar dates (e.g. a multi-day live
run) therefore distributes correctly across those dates.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from streettracker.analysis.makemodel.bodytype import body_type_for
from streettracker.analysis.makemodel.colour import colour_class_for
from streettracker.analysis.track_results import load_by_track, load_dvsa_labels
from streettracker.common.fileio import read_json
from streettracker.common.filememo import FileMemo
from streettracker.common.records import (
    BodyTypeTrackRow,
    ColourTrackRow,
    PeopleFile,
    PersonRow,
    TrackRow,
)
from streettracker.common.schema import LEFT_TO_RIGHT, RIGHT_TO_LEFT
from streettracker.common.session_files import SessionFiles

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
N_FASTEST = 8
# A track needs this many detections to be eligible for the "fastest" board --
# guards against 2-3 frame BotSORT ID-switch glitches that produce a huge
# net_disp / duration spike.
_FASTEST_MIN_DETECTIONS = 6
# What the page calls each direction, in its keys and its charts.
_DIRECTION_KEY: dict[str | None, str] = {LEFT_TO_RIGHT: "l2r", RIGHT_TO_LEFT: "r2l"}


def _walks_from_people_rows(rows: list[PersonRow]) -> list[dict[str, Any]]:
    """Fold one session's ``people`` rows into per-walk dicts (walk_id
    groups the BotSORT-split fragments). Category is dog walk > cyclist >
    jogger > walker (dog wins: a jogging dog owner is a dog walk)."""
    by_walk: dict[int, list[PersonRow]] = defaultdict(list)
    for r in rows:
        wid_raw = r.get("walk_id") or r.get("track_id")
        if wid_raw is None:
            continue
        try:
            by_walk[int(wid_raw)].append(r)
        except (TypeError, ValueError):
            continue
    walks: list[dict[str, Any]] = []
    for wid, frags in by_walk.items():
        first = min(frags, key=lambda r: float(r.get("time_start_unix") or 0.0))
        ts = first.get("time_start")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            continue
        lead = max(frags, key=lambda r: int(r.get("num_detections") or 0))
        kind = lead.get("kind")
        if any(r.get("dog_walker") for r in frags):
            cat = "dog walk"
        elif kind in ("cyclist", "jogger"):
            cat = kind
        else:
            cat = None  # plain walker: not mined for patterns
        rt = first.get("round_trip_id")
        walks.append(
            {
                "walk_id": wid,
                "date": dt.date().isoformat(),
                "minute": dt.hour * 60 + dt.minute,
                "cat": cat,
                "dkey": _DIRECTION_KEY.get(first.get("direction")),
                "start_unix": float(first.get("time_start_unix") or 0.0),
                "end_unix": max(float(r.get("time_end_unix") or 0.0) for r in frags),
                "round_trip_id": int(rt) if rt is not None else None,
            }
        )
    return walks


def _dir_counts() -> dict[str, int]:
    return {"l2r": 0, "r2l": 0, "total": 0}


def _dow_counts() -> dict[str, dict[str, int]]:
    return {d: _dir_counts() for d in DOW}


def _week_grid() -> list[list[int]]:
    return [[0] * 24 for _ in range(7)]


def _kind_counts() -> dict[str, int]:
    return dict.fromkeys(("walkers", "joggers", "cyclists", "dog_walks", "classified", "walks"), 0)


@dataclass(slots=True)
class Tally:
    """The running totals behind the stats page, for one session or for all.

    Everything here adds up: :meth:`merge` folds another tally in, and folding
    every session's tally in session order gives exactly what one pass over
    every record in that order would. That is what lets ``build_stats``
    remember each session's tally and redo only the sessions whose files
    changed.

    Order is part of the result, so ``merge`` keeps it. Ties in a chart go to
    whichever value was seen first, a mean depends on the order its floats were
    summed in, and the dicts' own order reaches the page. Lists are therefore
    joined in session order and dict keys keep first-seen order.
    """

    # Cars. One record ~= one pass.
    total: int = 0
    dates: set[str] = field(default_factory=set)
    daily: dict[str, dict[str, int]] = field(default_factory=dict)
    dow: dict[str, dict[str, int]] = field(default_factory=_dow_counts)
    by_day_15: dict[str, list[dict[str, int]]] = field(default_factory=dict)
    heatmap: list[list[int]] = field(default_factory=_week_grid)
    quarter_profile: list[int] = field(default_factory=lambda: [0] * 96)
    hour_totals: list[int] = field(default_factory=lambda: [0] * 24)
    speeds_all: list[float] = field(default_factory=list)
    speeds_l2r: list[float] = field(default_factory=list)
    speeds_r2l: list[float] = field(default_factory=list)
    colours: Counter[str] = field(default_factory=Counter)
    bodytypes: Counter[str] = field(default_factory=Counter)
    # plate -> DVSA make / year of first registration. The first session to
    # carry a plate decides both.
    makes_by_plate: dict[str, str] = field(default_factory=dict)
    years_by_plate: dict[str, int | None] = field(default_factory=dict)
    # Per-track speeds for the "fastest by make / colour" boards.
    speeds_by_make: dict[str, list[float]] = field(default_factory=dict)
    speeds_by_colour: dict[str, list[float]] = field(default_factory=dict)
    # (speed, session name, record) candidates for the fastest-cars board. A
    # session's tally keeps only its own top N_FASTEST: no other record of
    # that session can reach the overall top N_FASTEST.
    fastest: list[tuple[float, str, TrackRow]] = field(default_factory=list)
    # weekday -> (date, minute-of-day) of each R->L arrival / L->R departure,
    # for the class-schedule miner (infer_schedules).
    sched_arr: dict[int, list[tuple[str, int]]] = field(default_factory=dict)
    sched_dep: dict[int, list[tuple[str, int]]] = field(default_factory=dict)

    # People. A separate date set, so the cars' per-day mean keeps its own
    # denominator.
    p_total: int = 0
    p_dates: set[str] = field(default_factory=set)
    p_dow: dict[str, dict[str, int]] = field(default_factory=_dow_counts)
    p_heatmap: list[list[int]] = field(default_factory=_week_grid)
    p_hour: list[int] = field(default_factory=lambda: [0] * 24)
    p_dir: dict[str, int] = field(default_factory=lambda: {"l2r": 0, "r2l": 0})
    p_durations: list[float] = field(default_factory=list)
    p_kinds: dict[str, int] = field(default_factory=_kind_counts)
    # (category, dkey) -> (date, minute-of-day, away_minutes|None) per walk,
    # for the recurring-pattern miner (habitual_slots).
    p_habit: dict[tuple[str, str], list[tuple[str, int, float | None]]] = field(
        default_factory=dict
    )
    p_away_gaps: list[float] = field(default_factory=list)
    p_round_trips: int = 0
    # Chance-match floor, summed over the sessions whose sidecar carries the
    # time-shift control (analysis/round_trips.chance_round_trips).
    p_rt_chance: int = 0
    p_rt_chance_known: bool = False

    def merge(self, other: Tally) -> None:
        """Add ``other`` to this tally. ``other`` is left untouched and nothing
        of it is shared afterwards (a remembered tally must never change)."""
        self.total += other.total
        self.dates |= other.dates
        for date, counts in other.daily.items():
            _add_counts(self.daily.setdefault(date, _dir_counts()), counts)
        _add_nested(self.dow, other.dow)
        for date, quarters in other.by_day_15.items():
            mine = self.by_day_15.setdefault(date, [{"l2r": 0, "r2l": 0} for _ in range(96)])
            for into, add in zip(mine, quarters, strict=True):
                _add_counts(into, add)
        _add_grid(self.heatmap, other.heatmap)
        _add_row(self.quarter_profile, other.quarter_profile)
        _add_row(self.hour_totals, other.hour_totals)
        self.speeds_all.extend(other.speeds_all)
        self.speeds_l2r.extend(other.speeds_l2r)
        self.speeds_r2l.extend(other.speeds_r2l)
        self.colours.update(other.colours)
        self.bodytypes.update(other.bodytypes)
        for plate, make in other.makes_by_plate.items():
            if plate not in self.makes_by_plate:
                self.makes_by_plate[plate] = make
                self.years_by_plate[plate] = other.years_by_plate[plate]
        _extend_lists(self.speeds_by_make, other.speeds_by_make)
        _extend_lists(self.speeds_by_colour, other.speeds_by_colour)
        self.fastest.extend(other.fastest)
        _extend_lists(self.sched_arr, other.sched_arr)
        _extend_lists(self.sched_dep, other.sched_dep)

        self.p_total += other.p_total
        self.p_dates |= other.p_dates
        _add_nested(self.p_dow, other.p_dow)
        _add_grid(self.p_heatmap, other.p_heatmap)
        _add_row(self.p_hour, other.p_hour)
        _add_counts(self.p_dir, other.p_dir)
        self.p_durations.extend(other.p_durations)
        _add_counts(self.p_kinds, other.p_kinds)
        _extend_lists(self.p_habit, other.p_habit)
        self.p_away_gaps.extend(other.p_away_gaps)
        self.p_round_trips += other.p_round_trips
        self.p_rt_chance += other.p_rt_chance
        self.p_rt_chance_known = self.p_rt_chance_known or other.p_rt_chance_known


def _add_counts(into: dict[str, int], add: dict[str, int]) -> None:
    for key, n in add.items():
        into[key] = into.get(key, 0) + n


def _add_nested(into: dict[str, dict[str, int]], add: dict[str, dict[str, int]]) -> None:
    for key, counts in add.items():
        _add_counts(into[key], counts)


def _add_row(into: list[int], add: list[int]) -> None:
    for i, n in enumerate(add):
        into[i] += n


def _add_grid(into: list[list[int]], add: list[list[int]]) -> None:
    for row, add_row in zip(into, add, strict=True):
        _add_row(row, add_row)


_K = TypeVar("_K")
_V = TypeVar("_V")


def _extend_lists(into: dict[_K, list[_V]], add: dict[_K, list[_V]]) -> None:
    for key, values in add.items():
        into.setdefault(key, []).extend(values)


@dataclass(slots=True)
class _TrackAttributes:
    """What a session's sidecars say about its tracks, by track id.

    Body type and colour take the DVSA register's value where the track has a
    gated plate read (ground truth for a correctly read plate) and fall back
    to the confident CNN prediction for the unread majority. The low-res HSV
    vote (the record's ``color`` field) is never used: it scores about 40 %
    grouped against DVSA and drifts light cars to black or blue (review
    R11/E0.8).
    """

    body: dict[int, str] = field(default_factory=dict)
    colour: dict[int, str] = field(default_factory=dict)
    make: dict[int, str] = field(default_factory=dict)


def _read_dvsa_attributes(path: Path, tally: Tally, attrs: _TrackAttributes) -> None:
    """Fold a session's DVSA labels into ``attrs`` and the tally's makes."""
    for plate, row in load_dvsa_labels(path).items():
        make = (row.get("make") or "").strip()
        # Only plates still attributed to a track count as cars: labels
        # are cached forever, and the plate gate / parked-beacon
        # suppression / re-enrichment orphan them by clearing
        # track_ids (review R13/E0.2).
        if make and row.get("track_ids") and plate not in tally.makes_by_plate:
            tally.makes_by_plate[plate] = make
            year = row.get("year")
            tally.years_by_plate[plate] = year if isinstance(year, int) else None
        bt: str | None = body_type_for(row.get("make"), row.get("model"))
        col = colour_class_for(row.get("primary_colour"))
        for tid in row.get("track_ids", []):
            if bt:
                attrs.body[int(tid)] = bt
            if col:
                attrs.colour[int(tid)] = col
            if make:
                attrs.make[int(tid)] = make.upper()


def _add_predictions(files: SessionFiles, attrs: _TrackAttributes) -> None:
    """Give each track the register says nothing about the classifiers' body
    type and colour for it."""
    bodies: dict[int, BodyTypeTrackRow] = load_by_track(files.bodytype_by_track)
    for tid, body in bodies.items():
        if body_type := body.get("body_type"):
            attrs.body.setdefault(tid, body_type)
    colours: dict[int, ColourTrackRow] = load_by_track(files.colour_by_track)
    for tid, seen in colours.items():
        if colour := seen.get("colour"):
            attrs.colour.setdefault(tid, colour)


def _tally_person(tally: Tally, r: TrackRow, dt: datetime, dkey: str | None) -> None:
    wd = dt.weekday()
    tally.p_total += 1
    tally.p_dates.add(dt.date().isoformat())
    tally.p_dow[DOW[wd]]["total"] += 1
    tally.p_heatmap[wd][dt.hour] += 1
    tally.p_hour[dt.hour] += 1
    if dkey:
        tally.p_dow[DOW[wd]][dkey] += 1
        tally.p_dir[dkey] += 1
    dur = float(r.get("duration_visible") or 0.0)
    if dur > 0:
        tally.p_durations.append(dur)


def _tally_car(
    tally: Tally,
    session_name: str,
    r: TrackRow,
    dt: datetime,
    dkey: str | None,
    attrs: _TrackAttributes,
) -> None:
    date = dt.date().isoformat()
    wd = dt.weekday()
    tally.total += 1
    tally.dates.add(date)
    day = tally.daily.setdefault(date, _dir_counts())
    day["total"] += 1
    tally.dow[DOW[wd]]["total"] += 1
    tally.heatmap[wd][dt.hour] += 1
    tally.hour_totals[dt.hour] += 1
    tid = r.get("track_id")
    colour = attrs.colour.get(int(tid)) if tid is not None else None
    tally.colours[colour or "unknown"] += 1
    bt = attrs.body.get(tid) if tid is not None else None
    if bt:
        tally.bodytypes[bt] += 1
    if dkey:
        day[dkey] += 1
        tally.dow[DOW[wd]][dkey] += 1
        minute = dt.hour * 60 + dt.minute
        quarters = tally.by_day_15.setdefault(date, [{"l2r": 0, "r2l": 0} for _ in range(96)])
        quarters[minute // 15][dkey] += 1
        tally.quarter_profile[minute // 15] += 1
        sched = tally.sched_arr if dkey == "r2l" else tally.sched_dep
        sched.setdefault(wd, []).append((date, minute))

    sp = float(r.get("speed_px_s") or 0.0)
    tally.speeds_all.append(sp)
    if dkey == "l2r":
        tally.speeds_l2r.append(sp)
    elif dkey == "r2l":
        tally.speeds_r2l.append(sp)
    # Same detection guard for the fastest-cars board and the by-make /
    # by-colour boards: see _FASTEST_MIN_DETECTIONS.
    if (r.get("num_detections") or 0) >= _FASTEST_MIN_DETECTIONS:
        tally.fastest.append((sp, session_name, r))
        if sp > 0:
            make = attrs.make.get(int(tid)) if tid is not None else None
            if make:
                tally.speeds_by_make.setdefault(make, []).append(sp)
            if colour:
                tally.speeds_by_colour.setdefault(colour, []).append(sp)


def _tally_records(
    tally: Tally, session_name: str, data: list[TrackRow], attrs: _TrackAttributes
) -> None:
    for r in data:
        cls = r.get("class_name")
        if cls not in ("car", "person"):
            continue
        # Kinematics guardrail: tracks whose voted class is
        # contradicted by bbox geometry (today: car-shaped
        # "persons" -- persistently misclassified parked cars)
        # count as neither people nor cars.
        if r.get("class_suspect"):
            continue
        ts = r.get("time_start")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            continue
        dkey = _DIRECTION_KEY.get(r.get("direction"))
        if cls == "person":
            _tally_person(tally, r, dt, dkey)
        else:
            _tally_car(tally, session_name, r, dt, dkey, attrs)


def _tally_people_sidecar(tally: Tally, path: Path) -> None:
    """Fold a session's ``_people.json`` into the tally: the kind counts, the
    round-trip pairs and the points the pattern miner works from."""
    pdoc: PeopleFile = read_json(path, {})
    psum = pdoc.get("summary", {})
    kinds = tally.p_kinds
    kinds["walkers"] += int(psum.get("walkers") or 0)
    kinds["joggers"] += int(psum.get("joggers") or 0)
    kinds["cyclists"] += int(psum.get("cyclists") or 0)
    kinds["dog_walks"] += int(psum.get("dog_walkers") or 0)
    kinds["classified"] += int(psum.get("n_person_tracks") or 0)
    # Sidecars written before walk dedup lack "walks" -- count
    # their tracks 1:1 so the walks total stays comparable.
    kinds["walks"] += int(psum.get("walks") or psum.get("n_person_tracks") or 0)
    chance = psum.get("round_trips_chance")
    if chance is not None:
        tally.p_rt_chance += int(chance)
        tally.p_rt_chance_known = True

    # Per-walk rows feed round-trip pooling + the pattern miner.
    # Sidecars written before round trips lack these fields --
    # they just contribute no pairs / no away times.
    walks = _walks_from_people_rows(pdoc.get("people") or [])
    away_by_walk: dict[int, float] = {}
    rt_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for w in walks:
        if w["round_trip_id"] is not None:
            rt_groups[w["round_trip_id"]].append(w)
    for pair in rt_groups.values():
        if len(pair) != 2:
            continue
        pair.sort(key=lambda w: w["start_unix"])
        gap_min = (pair[1]["start_unix"] - pair[0]["end_unix"]) / 60.0
        tally.p_round_trips += 1
        tally.p_away_gaps.append(gap_min)
        away_by_walk[pair[0]["walk_id"]] = gap_min  # outbound leg only
    for w in walks:
        if w["cat"] and w["dkey"]:
            tally.p_habit.setdefault((w["cat"], w["dkey"]), []).append(
                (w["date"], w["minute"], away_by_walk.get(w["walk_id"]))
            )


def _stats_files(session_dir: Path) -> list[Path]:
    """The files a session's tally is computed from."""
    files = SessionFiles(session_dir)
    return [
        files.data,
        files.dvsa_labels,
        files.bodytype_by_track,
        files.colour_by_track,
        files.people,
    ]


def _tally_session(session_dir: Path) -> Tally:
    """Everything one session adds to the stats.

    Reads only that session's files (:func:`_stats_files`) and depends on
    nothing else: not the other sessions, not the speed calibration, not the
    plate gate. That is what makes it safe to remember.
    """
    files = SessionFiles(session_dir)
    tally = Tally()
    attrs = _TrackAttributes()
    _read_dvsa_attributes(files.dvsa_labels, tally, attrs)
    _add_predictions(files, attrs)
    _tally_records(tally, session_dir.name, read_json(files.data, []), attrs)
    _tally_people_sidecar(tally, files.people)
    # Stable, so equal speeds keep record order, as they would in one sort
    # over every session's records.
    tally.fastest = sorted(tally.fastest, key=lambda x: x[0], reverse=True)[:N_FASTEST]
    return tally


# A session's tally, remembered until one of its files changes. Sessions
# closed weeks ago never change, so a refresh re-reads only what did.
_SESSION_TALLIES: FileMemo[Tally] = FileMemo()


def session_tally(session_dir: Path) -> Tally:
    return _SESSION_TALLIES.get(
        str(session_dir), _stats_files(session_dir), lambda: _tally_session(session_dir)
    )
