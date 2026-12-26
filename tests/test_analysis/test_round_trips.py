"""Pairing a pass one way with the later pass back. The people step and the
showcase's classifier are tested on it too, each with its own limits."""

from __future__ import annotations

from dataclasses import dataclass

from streettracker.analysis.round_trips import Leg, chance_round_trips, pair_round_trips
from streettracker.common.schema import LEFT_TO_RIGHT, RIGHT_TO_LEFT

OUT, IN = LEFT_TO_RIGHT, RIGHT_TO_LEFT


@dataclass(slots=True)
class _Pass(Leg):
    who: str = ""


def _pass(start: float, direction: str, who: str = "", *, lasts: float = 10.0) -> _Pass:
    return _Pass(start, start + lasts, direction, who)


def _pairs(legs: list[_Pass], **rules) -> list[tuple[str, str]]:
    pairs = pair_round_trips(legs, min_gap_s=60.0, max_gap_s=600.0, **rules)
    return [(there.who, back.who) for there, back in pairs]


def test_a_return_takes_the_leg_that_ended_last() -> None:
    legs = [_pass(0, OUT, "a"), _pass(100, OUT, "b"), _pass(300, IN, "c"), _pass(400, IN, "d")]
    assert _pairs(legs) == [("b", "c"), ("a", "d")]
    # In whatever order they come.
    assert _pairs(legs[::-1]) == [("b", "c"), ("a", "d")]
    # The later start isn't the later end.
    legs[0] = _pass(0, OUT, "a", lasts=200.0)
    assert _pairs(legs) == [("a", "c"), ("b", "d")]


def test_the_first_of_two_that_ended_together() -> None:
    legs = [_pass(0, OUT, "a"), _pass(0, OUT, "b"), _pass(100, IN, "c")]
    assert _pairs(legs) == [("a", "c")]


def test_the_gap_limits_are_included() -> None:
    def gap(seconds: float) -> list[tuple[str, str]]:
        return _pairs([_pass(0, OUT, "a"), _pass(10 + seconds, IN, "b")])

    assert [bool(gap(s)) for s in (59.9, 60.0, 600.0, 600.1)] == [False, True, True, False]


def test_only_the_opposite_direction_and_the_same_traveller() -> None:
    assert _pairs([_pass(0, OUT, "a"), _pass(100, OUT, "b")]) == []
    assert _pairs([_pass(0, "", "a"), _pass(100, "", "b"), _pass(200, IN, "c")]) == []
    legs = [_pass(0, OUT, "a1"), _pass(100, OUT, "b1"), _pass(300, IN, "a2")]
    same = _pairs(legs, could_be_same=lambda there, back: there.who[0] == back.who[0])
    assert same == [("a1", "a2")]


def test_chance_keeps_none_of_a_lone_return() -> None:
    # The record has to be longer than two moves of ten minutes past the gap.
    trip = [_pass(0, OUT), _pass(100, IN)]
    assert chance_round_trips([], min_gap_s=60.0, max_gap_s=600.0) is None
    assert chance_round_trips(trip, min_gap_s=60.0, max_gap_s=600.0) is None
    legs = [*trip, _pass(5000, OUT)]
    before = [(leg.start_unix, leg.end_unix) for leg in legs]
    assert chance_round_trips(legs, min_gap_s=60.0, max_gap_s=600.0) == 0
    assert [(leg.start_unix, leg.end_unix) for leg in legs] == before


def test_chance_counts_what_the_move_brings_together() -> None:
    # The return moves on 1,200 s, to 100 s after the end of somebody else.
    legs = [_pass(0, OUT), _pass(100, IN), _pass(1190, OUT), _pass(5000, OUT)]
    assert chance_round_trips(legs, min_gap_s=60.0, max_gap_s=600.0) == 1
    never = chance_round_trips(
        legs, min_gap_s=60.0, max_gap_s=600.0, could_be_same=lambda there, back: False
    )
    assert never == 0
