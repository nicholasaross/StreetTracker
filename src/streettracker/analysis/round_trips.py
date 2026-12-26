"""Out-and-back trips: a pass one way, and a later pass back.

The people step pairs walks with this, and the showcase pairs a car's passes.
A pair only looks like somebody going and coming back. Where many people pass,
most pairs are coincidence, so :func:`chance_round_trips` says how many
coincidence alone makes. The excess is what is worth reporting.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

from streettracker.common.schema import OPPOSITE_DIRECTION, RIGHT_TO_LEFT


@dataclass(slots=True)
class Leg:
    """One pass. A subclass adds what else is known about whoever made it."""

    start_unix: float
    end_unix: float
    direction: str


L = TypeVar("L", bound=Leg)


def pair_round_trips(
    legs: Iterable[L],
    *,
    min_gap_s: float,
    max_gap_s: float,
    could_be_same: Callable[[L, L], bool] | None = None,
) -> list[tuple[L, L]]:
    """``(there, back)`` for every leg that looks like an earlier one's return.

    In order of start, each leg is tried as the return of a leg in the opposite
    direction that ended between ``min_gap_s`` and ``max_gap_s`` before it and
    that ``could_be_same`` accepts. The one that ended last is taken, and no
    leg joins two pairs. The lower limit keeps out a track whose direction
    flipped, which looks like an immediate return."""
    pairs: list[tuple[L, L]] = []
    waiting: list[L] = []  # ended, and not paired so far
    for leg in sorted(legs, key=lambda leg: leg.start_unix):
        opposite = OPPOSITE_DIRECTION.get(leg.direction)
        candidates = [
            there
            for there in waiting
            if there.direction == opposite
            and min_gap_s <= leg.start_unix - there.end_unix <= max_gap_s
            and (could_be_same is None or could_be_same(there, leg))
        ]
        if candidates:
            there = min(candidates, key=lambda there: leg.start_unix - there.end_unix)
            pairs.append((there, leg))
            waiting.remove(there)
        else:
            waiting.append(leg)
        waiting = [there for there in waiting if leg.start_unix - there.end_unix <= max_gap_s]
    return pairs


def chance_round_trips(
    legs: Sequence[L],
    *,
    min_gap_s: float,
    max_gap_s: float,
    could_be_same: Callable[[L, L], bool] | None = None,
) -> int | None:
    """How many pairs coincidence alone makes of these legs.

    Pairs them again with every right-to-left leg moved on by more than the
    longest gap, wrapping round at the end of the record. That parts every real
    return from its outward leg, and leaves the legs as many and as crowded as
    they were. On this pavement 75 to 80 % of the pairs survive it (2026-07-19,
    three sessions of several days).

    ``None`` when the record is shorter than two such moves, too short for the
    count to mean anything."""
    if not legs:
        return None
    first = min(leg.start_unix for leg in legs)
    span = max(leg.end_unix for leg in legs) - first
    shift = max_gap_s + 600.0
    if span < 2.0 * shift:
        return None

    def moved(leg: L) -> L:
        if leg.direction != RIGHT_TO_LEFT:
            return leg
        start = first + (leg.start_unix - first + shift) % span
        return replace(leg, start_unix=start, end_unix=start + (leg.end_unix - leg.start_unix))

    return len(
        pair_round_trips(
            [moved(leg) for leg in legs],
            min_gap_s=min_gap_s,
            max_gap_s=max_gap_s,
            could_be_same=could_be_same,
        )
    )
