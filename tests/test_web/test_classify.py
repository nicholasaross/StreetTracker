"""Unit tests for the behavioural vehicle classifier (web/classify.py).

The classifier is pure, so these drive :func:`classify_vehicle` directly with
synthetic trip sequences -- one per bucket plus the edge cases (single pass,
one-way-only, near-zero dwell, owner/parked priors, the chance control).
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest

from streettracker.web import classify
from streettracker.web.classify import (
    BRIEF,
    RESIDENT,
    UNCLASSIFIED,
    VISITOR,
    YMCA_STAFF,
    classify_vehicle,
)

_IN = classify._IN  # "right to left" — into the cul-de-sac
_OUT = classify._OUT  # "left to right" — out to the main road


def _trip(date: str, hhmm: str, direction: str, dur_s: float = 8.0):
    """One pass as the (start_unix, end_unix, direction, iso) tuple the
    classifier consumes. unix is derived from the ISO string so gap math and
    day/minute-of-day math agree."""
    iso = f"{date}T{hhmm}:00+01:00"
    start = datetime.fromisoformat(iso).timestamp()
    return (start, start + dur_s, direction, iso)


def test_resident_leaves_then_returns() -> None:
    # A genuine resident: many days of OUT in the morning, IN in the evening
    # (rests inside, leaves-and-returns well above coincidence).
    trips = []
    for d in range(1, 25, 2):  # 12 distinct days across three weeks
        day = f"2026-06-{d:02d}"
        trips.append(_trip(day, "08:30", _OUT))
        trips.append(_trip(day, "17:45", _IN))
    c = classify_vehicle(trips)
    assert c.bucket == RESIDENT
    assert c.certainty in ("medium", "high")


def test_occasional_out_and_back_is_not_resident() -> None:
    # Just a couple of leave-then-return days do NOT make a resident -- the
    # round trips must exceed the coincidence floor and/or span many days.
    trips = []
    for day in ("2026-06-01", "2026-06-03"):
        trips.append(_trip(day, "08:30", _OUT))
        trips.append(_trip(day, "17:45", _IN))
    c = classify_vehicle(trips)
    assert c.bucket != RESIDENT


def test_ymca_staff_long_weekday_stay() -> None:
    # Mon-Fri: IN ~08:00, OUT ~17:00 (a full working day), tight arrival.
    trips = []
    for day in ("2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05"):
        trips.append(_trip(day, "08:05", _IN))
        trips.append(_trip(day, "17:10", _OUT))
    c = classify_vehicle(trips)
    assert c.bucket == YMCA_STAFF
    assert c.evidence["median_dwell_min"] > classify.VISITOR_MAX_MIN


def test_visitor_short_class_stay() -> None:
    # Arrives ~10:45, leaves ~11:55 (~70 min gym class), a couple of dates.
    trips = []
    for day in ("2026-06-01", "2026-06-04", "2026-06-11"):
        trips.append(_trip(day, "10:45", _IN))
        trips.append(_trip(day, "11:55", _OUT))
    c = classify_vehicle(trips)
    assert c.bucket == VISITOR
    assert 20 < c.evidence["median_dwell_min"] < classify.VISITOR_MAX_MIN


def test_brief_drop_off() -> None:
    # In and straight back out within a few minutes, repeatedly.
    trips = []
    for day in ("2026-06-01", "2026-06-02", "2026-06-03"):
        trips.append(_trip(day, "09:00", _IN))
        trips.append(_trip(day, "09:03", _OUT))
    c = classify_vehicle(trips)
    assert c.bucket == BRIEF


def test_single_sighting_is_unclassified() -> None:
    c = classify_vehicle([_trip("2026-06-01", "12:00", _IN)])
    assert c.bucket == UNCLASSIFIED
    assert c.certainty == "low"


def test_one_way_only_is_unclassified() -> None:
    # Seen several times but always the same direction -> can't tell order.
    trips = [_trip(d, "12:00", _IN) for d in ("2026-06-01", "2026-06-02", "2026-06-03")]
    c = classify_vehicle(trips)
    assert c.bucket == UNCLASSIFIED


def test_in_first_visitor_is_not_resident() -> None:
    # Regression: a car that consistently arrives-then-leaves (IN-first) is a
    # visitor, NOT a resident -- even if the operator has tagged its owner. An
    # owner/name tag means "known car", not "resident", so it must not flip the
    # bucket (this was the WJ60VDR "Granny & Pop" bug).
    trips = []
    for day in ("2026-06-01", "2026-06-04", "2026-06-11", "2026-06-18"):
        trips.append(_trip(day, "11:30", _IN))
        trips.append(_trip(day, "13:00", _OUT))  # ~90 min visit
    c = classify_vehicle(trips)
    assert c.bucket == VISITOR


def test_variable_dwell_visitor_is_not_brief() -> None:
    # A car with some short pops AND some multi-hour stays is a visitor with
    # variable dwell, not a "brief" drop-off vehicle.
    trips = [
        _trip("2026-06-01", "10:00", _IN),
        _trip("2026-06-01", "10:08", _OUT),  # 8 min
        _trip("2026-06-04", "12:00", _IN),
        _trip("2026-06-04", "12:06", _OUT),  # 6 min
        _trip("2026-06-08", "11:00", _IN),
        _trip("2026-06-08", "14:30", _OUT),  # 3.5 h — a real visit
    ]
    c = classify_vehicle(trips)
    assert c.bucket != BRIEF


def test_arrive_bias_is_not_resident() -> None:
    # Seen arriving (IN) far more than leaving -- a frequent VISITOR pattern, not
    # a resident. A mere arrive-bias must not tip it to resident (it lacks the
    # genuine leave-then-return of someone based inside).
    trips = []
    for d in range(1, 21):
        day = f"2026-06-{d:02d}"
        trips.append(_trip(day, "14:00", _IN))
        trips.append(_trip(day, "15:30", _IN))
    trips.append(_trip("2026-06-05", "09:00", _OUT))
    trips.append(_trip("2026-06-12", "09:00", _OUT))
    c = classify_vehicle(trips)
    assert c.bucket != RESIDENT


def test_parked_episodes_alone_do_not_force_resident() -> None:
    # A parked stint is no longer a resident shortcut (it over-fired on
    # visitors/vans that briefly sit in view); residence needs leave-then-return.
    trips = []
    for day in ("2026-06-01", "2026-06-04", "2026-06-11"):
        trips.append(_trip(day, "10:45", _IN))
        trips.append(_trip(day, "11:55", _OUT))  # arrive-then-leave = visitor
    c = classify_vehicle(trips, parked_episodes=[{"first_seen": "x"}])
    assert c.bucket != RESIDENT


def test_chance_control_none_on_short_span() -> None:
    # A single-day record is far shorter than 2x the shift window.
    c = classify_vehicle([_trip("2026-06-01", "08:00", _IN), _trip("2026-06-01", "09:00", _OUT)])
    assert c.evidence["round_trips_chance"] is None


def test_chance_control_runs_on_long_span() -> None:
    # A multi-week record is long enough for the time-shift null model.
    c = classify_vehicle(
        [_trip(d, "10:00", _IN) for d in ("2026-06-01", "2026-06-15", "2026-07-01")]
        + [_trip(d, "11:00", _OUT) for d in ("2026-06-01", "2026-06-15", "2026-07-01")]
    )
    assert isinstance(c.evidence["round_trips_chance"], int)


def test_evidence_is_serialisable_and_scored() -> None:
    c = classify_vehicle([_trip("2026-06-01", "08:30", _OUT), _trip("2026-06-01", "17:45", _IN)])
    d = c.to_json_dict()
    assert d["bucket"] in classify.BUCKETS
    assert 0.0 <= d["score"] <= 1.0
    assert isinstance(d["evidence"], dict)


def test_evidence_over_forty_busy_days() -> None:
    """160 passes at random: the pairing, its chance control and the dwell on
    more than a hand-made case. The numbers come from the code before the
    pairing was shared with the people step (2026-12-26)."""
    rng = random.Random(11)
    first = datetime(2026, 6, 1, tzinfo=timezone.utc)
    trips = []
    for _ in range(160):
        start = first + timedelta(seconds=rng.uniform(0.0, 40 * 86400.0))
        end = start.timestamp() + rng.uniform(4.0, 30.0)
        direction = rng.choice([_OUT, _IN])
        trips.append((start.timestamp(), end, direction, start.isoformat(timespec="seconds")))
    c = classify_vehicle(trips)
    expected = {
        "in_passes": 68,
        "out_passes": 92,
        "days_out_first": 22,
        "days_in_first": 18,
        "round_trips": 50,
        "round_trips_chance": 54,
        "round_trips_in_first": 26,
        "round_trips_out_first": 24,
        "net_out_round_trips": -30,
        "median_dwell_min": 216.7,
    }
    assert {k: c.evidence[k] for k in expected} == expected
    assert (c.bucket, c.score) == (VISITOR, 0.7)


def test_a_pass_in_no_known_direction_is_ignored() -> None:
    known = [_trip("2026-06-01", "08:30", _OUT), _trip("2026-06-01", "17:45", _IN)]
    odd = [_trip("2026-06-01", "12:00", "unknown"), _trip("2026-06-01", "12:05", "")]
    assert classify_vehicle(known + odd) == classify_vehicle(known)


_WEEK = [f"2026-06-{d:02d}" for d in range(1, 6)]  # Monday to Friday


_OUTCOMES = {
    "too few": (
        [_trip("2026-06-01", "12:00", _IN)],
        (UNCLASSIFIED, "low", 0.0, "Too few sightings to classify."),
    ),
    "only out": (
        [_trip(day, "12:00", _OUT) for day in _WEEK[:3]],
        (
            UNCLASSIFIED,
            "low",
            0.0,
            "seen 3× over 3 days; only ever caught leaving — can't tell its travel pattern "
            "apart → Unclassified (low).",
        ),
    ),
    "leaves and returns": (
        # Every other day: on a daily pattern, chance pairs as many.
        [
            _trip(f"2026-06-{day:02d}", hhmm, direction)
            for day in range(1, 25, 2)
            for hhmm, direction in (("08:30", _OUT), ("17:45", _IN))
        ],
        (
            RESIDENT,
            "high",
            0.84,
            "seen 24× over 12 days; leaves and returns 12 more times than coincidence "
            "(12 round trips vs ~0 by chance) → Resident (high).",
        ),
    ),
    "leaves first, returns unseen": (
        [
            *(_trip(f"2026-06-{day:02d}", "08:30", _OUT) for day in range(1, 10)),
            _trip("2026-06-12", "17:45", _IN),
        ],
        (
            RESIDENT,
            "medium",
            0.533,
            "seen 10× over 10 days; leaves first on 9 of 10 days (vs 1 arrivals-first) "
            "→ Resident (medium).",
        ),
    ),
    "in and out": (
        [t for day in _WEEK[:3] for t in (_trip(day, "09:00", _IN), _trip(day, "09:03", _OUT))],
        (
            BRIEF,
            "high",
            0.75,
            "seen 6× over 3 days; 3/3 passes were in-and-out (~3 min) → Brief / drop-off (high).",
        ),
    ),
    "in and out, but one long stay": (
        # The one time it was seen to stay fits a day's work. The drop-offs
        # are asked about first.
        [
            *(
                _trip(day, hhmm, direction)
                for day in _WEEK[:4]
                for hhmm, direction in (("12:00", _IN), ("12:00", _OUT), ("12:05", _IN))
            ),
            _trip(_WEEK[4], "12:00", _IN),
            _trip(_WEEK[4], "16:00", _OUT),
        ],
        (
            BRIEF,
            "high",
            0.75,
            "seen 14× over 5 days; 4/5 passes were in-and-out (~5 min) → Brief / drop-off (high).",
        ),
    ),
    "all day, every weekday": (
        [t for day in _WEEK for t in (_trip(day, "08:05", _IN), _trip(day, "17:10", _OUT))],
        (
            YMCA_STAFF,
            "high",
            0.783,
            "seen 10× over 5 days; arrives 08:05 on weekdays, stays ~9.1 h → YMCA staff (high).",
        ),
    ),
    "every weekday, leaving unseen": (
        [*(_trip(day, "08:05", _IN) for day in _WEEK), _trip("2026-06-08", "17:10", _OUT)],
        (
            YMCA_STAFF,
            "medium",
            0.6,
            "seen 6× over 6 days; arrives 08:05 on most weekdays (work-rota pattern) "
            "→ YMCA staff (medium).",
        ),
    ),
    "an hour's class": (
        [t for day in _WEEK[::2] for t in (_trip(day, "10:45", _IN), _trip(day, "11:55", _OUT))],
        (
            VISITOR,
            "medium",
            0.53,
            "seen 6× over 3 days; arrives, stays ~70 min, then leaves → Visitor (medium).",
        ),
    ),
    "leaving unseen": (
        [_trip("2026-06-01", "10:45", _IN), _trip("2026-06-06", "15:00", _OUT)],
        (
            VISITOR,
            "medium",
            0.42,
            "seen 2× over 2 days; arrives then leaves (short-stay pattern) → Visitor (medium).",
        ),
    ),
    "out and back once": (
        [_trip("2026-06-01", "08:30", _OUT), _trip("2026-06-01", "17:45", _IN)],
        (
            VISITOR,
            "medium",
            0.51,
            "seen 2× over 1 day; appears to leave-and-return, but no more than coincidence "
            "→ Visitor (medium).",
        ),
    ),
}


@pytest.mark.parametrize("name", list(_OUTCOMES))
def test_every_outcome_in_full(name: str) -> None:
    """The bucket, the certainty, the score and the sentence on the car's page."""
    trips, expected = _OUTCOMES[name]
    c = classify_vehicle(trips)
    assert (c.bucket, c.certainty, c.score, c.reason) == expected
    assert c.evidence.get("score", 0.0) == c.score


def test_the_evidence_in_the_order_the_page_lists_it() -> None:
    trips = _OUTCOMES["all day, every weekday"][0]
    c = classify_vehicle(trips, parked_episodes=[{"first_seen": "x"}, {"first_seen": "y"}])
    assert list(c.evidence.items()) == [
        ("n_sightings", 10),
        ("parked_episodes", 2),
        ("in_passes", 5),
        ("out_passes", 5),
        ("n_days", 5),
        ("days_out_first", 0),
        ("days_in_first", 5),
        ("round_trips", 5),
        ("round_trips_chance", 4),
        ("round_trips_in_first", 5),
        ("round_trips_out_first", 0),
        ("median_dwell_min", 544.9),
        ("weekday_frac", 1.0),
        ("median_arrival", "08:05"),
        ("arrival_std_min", 0.0),
        ("net_out_round_trips", -4),
        ("score", 0.783),
    ]
    # One pass is not enough to say more than how often it was seen.
    c = classify_vehicle(trips[:1], parked_episodes=[{"first_seen": "x"}])
    assert c.evidence == {"n_sightings": 1, "parked_episodes": 1}


def test_the_weekday_share_is_of_every_pass() -> None:
    trips = [_trip(day, "08:30", _OUT) for day in _WEEK[:3]]
    trips.append(_trip("2026-06-06", "17:45", _IN))  # a Saturday, and its only arrival
    assert classify_vehicle(trips).evidence["weekday_frac"] == 0.75


def test_a_pass_with_an_unreadable_time_counts_but_on_no_day() -> None:
    """Its position in time comes from the seconds, so it is still paired."""
    start, end, direction, _iso = _trip("2026-06-02", "17:45", _IN)
    trips = [_trip("2026-06-02", "08:30", _OUT), (start, end, direction, "yesterday")]
    c = classify_vehicle(trips)
    assert (c.evidence["n_sightings"], c.evidence["n_days"], c.evidence["round_trips"]) == (2, 1, 1)
    assert "median_arrival" not in c.evidence and "arrival_std_min" not in c.evidence
    # Without a single readable time there is no weekday to speak of.
    nameless = [(s, e, d, "") for s, e, d, _ in trips]
    c = classify_vehicle(nameless)
    assert (c.evidence["n_days"], c.evidence["weekday_frac"]) == (0, 0.0)
    assert c.bucket == VISITOR
