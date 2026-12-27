"""Behavioural classification of showcase cars into traffic buckets.

The camera watches a **closed cul-de-sac**: the only road in/out passes it,
homes are up the road, and a YMCA gym sits at the dead end. So there is one
travel axis with two directions:

* **IN** (into the pocket, toward both the homes *and* the gym) =
  ``"right to left"``.
* **OUT** (back to the main road) = ``"left to right"``.

Residents and YMCA people use the *same* two directions -- what separates them
is the **order** of a paired trip and where they rest overnight:

===============  ================  =======================================
Bucket           Rests overnight   Signature
===============  ================  =======================================
``resident``     inside (home)     OUT-first: leaves, later returns
``ymca_staff``   outside           IN-first + long stay (most of a day)
``visitor``      outside           IN-first + short stay (~1 h class)
``brief``        --                in-and-out with near-zero dwell
                                   (drop-off / courier / turnaround)
``unclassified`` --                too little evidence to call
===============  ================  =======================================

The single strongest, most missed-read-robust signal is the **direction of a
car's first crossing each day**: a resident starts the day inside so their
first move is OUT; a YMCA person starts outside so their first move is IN. Same-
day round-trip pairing then supplies the **dwell** that splits IN-first cars
into visitor vs staff. Certainty is kept honest by a **time-shift chance
control** (:mod:`streettracker.analysis.round_trips`) so coincidental
pairings on this quiet street don't inflate it.

Pure and deterministic: no I/O, no wall clock. :func:`classify_vehicle` takes
one car's pooled trips and returns a :class:`VehicleClassification`.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

from streettracker.analysis.round_trips import Leg, chance_round_trips, pair_round_trips
from streettracker.common.schema import LEFT_TO_RIGHT, RIGHT_TO_LEFT

# Scene semantics: IN = toward the homes + gym, OUT = toward the main road.
_OUT = LEFT_TO_RIGHT
_IN = RIGHT_TO_LEFT

# Buckets.
RESIDENT = "resident"
YMCA_STAFF = "ymca_staff"
VISITOR = "visitor"
BRIEF = "brief"
UNCLASSIFIED = "unclassified"
BUCKETS = (RESIDENT, YMCA_STAFF, VISITOR, BRIEF, UNCLASSIFIED)

# Human labels, reused by the classifier's justification + the eval script.
# (The templates carry their own emoji-prefixed labels.)
BUCKET_LABEL = {
    RESIDENT: "Resident",
    YMCA_STAFF: "YMCA staff",
    VISITOR: "Visitor",
    BRIEF: "Brief / drop-off",
    UNCLASSIFIED: "Unclassified",
}

# --- pairing / dwell thresholds -------------------------------------------
# A round-trip pair joins an outbound leg to a later opposite-direction leg
# whose gap is in [min, max]. The floor drops BotSORT direction-flip artifacts
# (which surface as a near-instant "return", often overlapping); the ceiling
# bounds a stay to a long working day, beyond which it is a separate trip.
PAIR_MIN_GAP_S = 45.0
PAIR_MAX_GAP_S = 12.0 * 3600.0

# Dwell bands (minutes) for an IN-first stay.
BRIEF_MAX_MIN = 12.0  # drop-off / courier / turnaround
VISITOR_MAX_MIN = 150.0  # a gym class (+ a coffee); longer reads as staff
# A car with even a modest share of genuinely long stays isn't a "brief"
# drop-off vehicle -- it's a visitor with variable dwell.
BRIEF_LONG_MIN = 30.0  # a stay past this is not a drop-off
BRIEF_LONG_SHARE_MAX = 0.25  # brief only if fewer than this fraction are long

# Day boundary anchored at 04:00 so a late-evening return and the same
# morning's departure land on one "activity day" (and a rare post-midnight
# return doesn't spawn a spurious IN-first day).
_DAY_ANCHOR_HOURS = 4

# Regularity gates for the staff signal (a work rota: most weekdays, same
# clock time each morning).
STAFF_MIN_DAYS = 4
STAFF_WEEKDAY_FRAC = 0.8
STAFF_ARRIVAL_STD_MAX = 75.0  # minutes

# Evidence gate: below this many sightings we can't say anything.
MIN_SIGHTINGS = 2

# Resident test (deliberately strict -- bias toward calling a car a visitor).
# A resident is based INSIDE, so it genuinely leaves-then-returns. But on a
# busy trajectory apparent out-and-backs happen by coincidence, so we require
# the OUT-first round trips to EXCEED the time-shift chance floor by this much
# (the same null model people.py uses). ``RESIDENT_RT_EXCESS`` net round trips
# is the primary signal. A commuter whose same-day return we often miss can
# still qualify via a strongly leaves-first daily pattern sustained over many
# days (``RESIDENT_OUT_RATIO`` / ``RESIDENT_MIN_DAYS``). Everything else -- a
# mere arrive-bias, a single parked stint, a few coincidental pairs -- is NOT
# enough for resident and falls through to visitor.
RESIDENT_RT_EXCESS = 3
RESIDENT_OUT_RATIO = 3.0
RESIDENT_MIN_OUT_DAYS = 3
RESIDENT_MIN_DAYS = 10

# Certainty bands from the 0..1 score.
_HIGH = 0.66
_MEDIUM = 0.4


@dataclass(slots=True)
class VehicleClassification:
    """One car's inferred bucket with a certainty band and justification."""

    bucket: str
    certainty: str  # "low" | "medium" | "high"
    score: float  # 0..1
    reason: str  # human-readable justification
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


# A pooled trip: (start_unix, end_unix, direction, time_start_iso).
Trip = tuple[float, float, str, str]


@dataclass(slots=True)
class _Trip(Leg):
    iso: str


@dataclass(slots=True)
class _Pair:
    polarity: str  # "out_first" (resident) | "in_first" (ymca)
    dwell_min: float


def _to_trips(trips: list[Trip]) -> list[_Trip]:
    out = [_Trip(float(s), float(e), d, iso) for (s, e, d, iso) in trips if d in (_IN, _OUT)]
    out.sort(key=lambda t: t.start_unix)
    return out


def _activity_date(iso: str) -> str | None:
    """The 04:00-anchored local date of an ISO-local timestamp, or ``None``."""
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return (dt - timedelta(hours=_DAY_ANCHOR_HOURS)).date().isoformat()


def _minute_of_day(iso: str) -> int | None:
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return dt.hour * 60 + dt.minute


def _weekday(iso: str) -> int | None:
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return dt.weekday()


def _pair_trips(trips: list[_Trip]) -> list[_Pair]:
    """The car's round trips. The earlier leg's direction sets the polarity:
    OUT-first (left then returned) is resident-like; IN-first (arrived then
    left) is YMCA-like. ``dwell_min`` is the time between the two legs."""
    pairs = pair_round_trips(trips, min_gap_s=PAIR_MIN_GAP_S, max_gap_s=PAIR_MAX_GAP_S)
    return [
        _Pair(
            polarity="out_first" if there.direction == _OUT else "in_first",
            dwell_min=(back.start_unix - there.end_unix) / 60.0,
        )
        for there, back in pairs
    ]


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _band(score: float) -> str:
    if score >= _HIGH:
        return "high"
    if score >= _MEDIUM:
        return "medium"
    return "low"


@dataclass(frozen=True, slots=True)
class _Habits:
    """What a car's trips show, before anything is made of it."""

    n_in: int  # passes toward the homes and the gym
    n_out: int
    n_days: int
    days_out_first: int  # the days whose first crossing was OUT
    pairs: list[_Pair]  # its round trips
    chance: int | None  # how many of them coincidence alone would give
    median_dwell: float | None  # minutes
    weekday_frac: float  # of its passes, either way
    median_arrival: str | None  # "HH:MM"
    arrival_std: float | None  # minutes

    @property
    def days_in_first(self) -> int:
        return self.n_days - self.days_out_first

    @property
    def n_out_first(self) -> int:
        """Its round trips that start with leaving."""
        return sum(1 for p in self.pairs if p.polarity == "out_first")

    @property
    def net_out(self) -> int:
        """How many more of those there are than coincidence would give."""
        return self.n_out_first - (self.chance or 0)

    def evidence(self) -> dict[str, Any]:
        """The figures behind the answer, for ``/api/cars``. The car's page
        gives the answer and the reason."""
        ev: dict[str, Any] = {
            "in_passes": self.n_in,
            "out_passes": self.n_out,
            "n_days": self.n_days,
            "days_out_first": self.days_out_first,
            "days_in_first": self.days_in_first,
            "round_trips": len(self.pairs),
            "round_trips_chance": self.chance,
            "round_trips_in_first": len(self.pairs) - self.n_out_first,
            "round_trips_out_first": self.n_out_first,
            "median_dwell_min": (
                round(self.median_dwell, 1) if self.median_dwell is not None else None
            ),
            "weekday_frac": round(self.weekday_frac, 2),
        }
        if self.median_arrival is not None:
            ev["median_arrival"] = self.median_arrival
        if self.arrival_std is not None:
            ev["arrival_std_min"] = round(self.arrival_std, 1)
        ev["net_out_round_trips"] = self.net_out
        return ev


def _habits(ts: list[_Trip]) -> _Habits:
    # The direction of each day's first crossing.
    first_move: dict[str, str] = {}
    for t in ts:  # in time order
        day = _activity_date(t.iso)
        if day is not None:
            first_move.setdefault(day, t.direction)

    # Same-day round-trip pairing -> polarity + dwell, with a chance floor.
    # Dwell for the visitor/staff split comes from IN-first stays (falling
    # back to whatever pairs exist).
    pairs = _pair_trips(ts)
    stays = [p for p in pairs if p.polarity == "in_first"] or pairs

    # How regular it is, for the staff rota signal: the time it arrives, and
    # how much of its traffic is on weekdays. That share is of every pass, not
    # just the arrivals: often only one or two of those were read, and then one
    # weekday would make it 100 %.
    in_minutes = [m for t in ts if t.direction == _IN and (m := _minute_of_day(t.iso)) is not None]
    weekdays = [wd for t in ts if (wd := _weekday(t.iso)) is not None]
    arrival = int(statistics.median(in_minutes)) if in_minutes else None
    return _Habits(
        n_in=sum(1 for t in ts if t.direction == _IN),
        n_out=sum(1 for t in ts if t.direction == _OUT),
        n_days=len(first_move),
        days_out_first=sum(1 for d in first_move.values() if d == _OUT),
        pairs=pairs,
        chance=chance_round_trips(ts, min_gap_s=PAIR_MIN_GAP_S, max_gap_s=PAIR_MAX_GAP_S),
        median_dwell=statistics.median(p.dwell_min for p in stays) if stays else None,
        weekday_frac=sum(1 for wd in weekdays if wd < 5) / len(weekdays) if weekdays else 0.0,
        median_arrival=f"{arrival // 60:02d}:{arrival % 60:02d}" if arrival is not None else None,
        arrival_std=statistics.pstdev(in_minutes) if len(in_minutes) >= 2 else None,
    )


# --- the decision cascade --------------------------------------------------
# One question per bucket, asked in the order of classify_vehicle. Each gives
# the bucket, the reason in words and a score, or None for "ask the next one".
_Verdict = tuple[str, str, float]


def _one_way_only(h: _Habits) -> _Verdict | None:
    """A car we only ever caught going one way carries no order information --
    in a closed pocket it must travel both ways, so a one-direction record is
    a read-rate artifact (ANPR is direction-asymmetric), not behaviour."""
    if h.n_in and h.n_out:
        return None
    only = "arriving" if h.n_in else "leaving"
    return UNCLASSIFIED, f"only ever caught {only} — can't tell its travel pattern apart", 0.0


def _lives_here(h: _Habits) -> _Verdict | None:
    """Genuine leave-then-return ABOVE the coincidence floor (or a strongly
    leaves-first daily pattern sustained over many days). This is deliberately
    strict: a mere arrive-bias, a single parked stint, or a few coincidental
    out-and-backs are NOT enough -- such cars fall through to visitor. See the
    RESIDENT_* constants."""
    long_known = 0.1 * _clamp(h.n_days / 30.0)
    if h.net_out >= RESIDENT_RT_EXCESS and h.days_out_first >= h.days_in_first:
        reason = (
            f"leaves and returns {h.net_out} more times than coincidence "
            f"({h.n_out_first} round trips vs ~{h.chance or 0} by chance)"
        )
        return RESIDENT, reason, 0.5 + 0.3 * _clamp(h.net_out / 8.0) + long_known
    if (
        h.days_out_first >= RESIDENT_OUT_RATIO * h.days_in_first
        and h.days_out_first >= RESIDENT_MIN_OUT_DAYS
        and h.n_days >= RESIDENT_MIN_DAYS
    ):
        reason = (
            f"leaves first on {h.days_out_first} of {h.n_days} days "
            f"(vs {h.days_in_first} arrivals-first)"
        )
        return RESIDENT, reason, 0.5 + long_known
    return None


def _drops_off(h: _Habits) -> _Verdict | None:
    """A true drop-off/courier NEVER stays long; a car with even a modest share
    of multi-hour stays is a visitor with variable dwell, not "brief"."""
    n = len(h.pairs)
    brief = [p.dwell_min for p in h.pairs if p.dwell_min <= BRIEF_MAX_MIN]
    n_long = sum(1 for p in h.pairs if p.dwell_min > BRIEF_LONG_MIN)
    if not n or len(brief) / n < 0.6 or n_long / n >= BRIEF_LONG_SHARE_MAX:
        return None
    reason = f"{len(brief)}/{n} passes were in-and-out (~{statistics.median(brief):.0f} min)"
    return BRIEF, reason, 0.45 + 0.3 * _clamp(len(brief) / 3.0)


def _works_there(h: _Habits) -> _Verdict | None:
    """A work rota: most weekdays, the same time each morning, a long stay."""
    rota = (
        h.n_days >= STAFF_MIN_DAYS
        and h.weekday_frac >= STAFF_WEEKDAY_FRAC
        and (h.arrival_std is None or h.arrival_std <= STAFF_ARRIVAL_STD_MAX)
    )
    if not rota or (h.median_dwell is not None and h.median_dwell <= VISITOR_MAX_MIN):
        return None
    net_pairs = max(0, len(h.pairs) - (h.chance or 0))
    score = 0.4 + 0.2 * _clamp(net_pairs / 3.0) + 0.2 * _clamp(h.n_days / 6.0)
    if h.median_dwell is None:
        reason = f"arrives {h.median_arrival} on most weekdays (work-rota pattern)"
        return YMCA_STAFF, reason, score
    reason = f"arrives {h.median_arrival} on weekdays, stays ~{h.median_dwell / 60:.1f} h"
    return YMCA_STAFF, reason, score + 0.15


def _visits(h: _Habits) -> _Verdict:
    if h.days_out_first > h.days_in_first:
        reason = "appears to leave-and-return, but no more than coincidence"
    elif h.median_dwell is not None:
        reason = f"arrives, stays ~{h.median_dwell:.0f} min, then leaves"
    else:
        reason = "arrives then leaves (short-stay pattern)"
    dwell_known = 0.1 if h.median_dwell is not None else 0.0
    return VISITOR, reason, 0.4 + 0.2 * _clamp(h.n_days / 20.0) + dwell_known


def classify_vehicle(
    trips: list[Trip],
    *,
    parked_episodes: list[dict[str, Any]] | tuple[Any, ...] = (),
) -> VehicleClassification:
    """Classify one car from its pooled trips (across every session).

    ``trips`` is ``(start_unix, end_unix, direction, time_start_iso)`` per
    pass. ``parked_episodes`` (a car that repeatedly sits parked in view) is the
    one non-behavioural resident prior -- a physically stationary car on this
    street lives here. NOTE: an operator ``owner``/``name`` tag is deliberately
    NOT a prior: it means "I know whose car this is" (which includes visiting
    family), not "resident". The operator asserts a bucket via the explicit
    ``classification_override``, kept orthogonal to identity. See the module
    docstring for the model.
    """
    ts = _to_trips(list(trips))
    ev: dict[str, Any] = {"n_sightings": len(ts)}
    if parked_episodes:
        ev["parked_episodes"] = len(parked_episodes)
    if len(ts) < MIN_SIGHTINGS:
        return VehicleClassification(UNCLASSIFIED, "low", 0.0, "Too few sightings to classify.", ev)

    h = _habits(ts)
    bucket, why, score = (
        _one_way_only(h) or _lives_here(h) or _drops_off(h) or _works_there(h) or _visits(h)
    )
    score = _clamp(score)
    certainty = "low" if bucket == UNCLASSIFIED else _band(score)
    seen = f"seen {len(ts)}× over {h.n_days} day{'s' if h.n_days != 1 else ''}"
    return VehicleClassification(
        bucket=bucket,
        certainty=certainty,
        score=round(score, 3),
        reason=f"{seen}; {why} → {BUCKET_LABEL[bucket]} ({certainty}).",
        evidence={**ev, **h.evidence(), "score": round(score, 3)},
    )
