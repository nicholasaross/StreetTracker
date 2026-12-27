"""SnapPlanner: the road gate's triggers, the pipeline path and the door zone.

The trajectories are synthetic: a box moving along a straight stripe of road.
"""

from __future__ import annotations

import random
from itertools import permutations

import numpy as np
import pytest

from streettracker.common.door_zone import DoorZone
from streettracker.device.snap_planner import (
    RoadGate,
    RoadGateConfig,
    SnapDecision,
    SnapPlanner,
    SnapPlannerConfig,
    _pick_pipeline_interval,
    compute_quality_score,
)

FW, FH = 896, 512


# ----------------------------------------------------------------------
# Pure helpers


def test_compute_quality_score_zero_for_degenerate_bbox() -> None:
    assert compute_quality_score((10, 10, 10, 10), (FW, FH)) == 0.0
    assert compute_quality_score((10, 10, 10, 20), (FW, FH)) == 0.0


def test_compute_quality_score_saturates_above_25pct_area() -> None:
    """Area term should cap at 1.0; sharpness=None reads as fully sharp."""
    # 600 * 400 / (896 * 512) ~= 52 %, well above the 25 % saturation knee.
    s = compute_quality_score((0, 0, 600, 400), (FW, FH))
    assert s == pytest.approx(1.0)


# ----------------------------------------------------------------------
# Road-gate mode (polygon + axis trigger crossings)
#
# Synthetic polygon: a horizontal stripe across the centre of the frame.
# Principal axis runs along +x ; the y-axis flip rule picks the +x axis
# because the stripe's variance in x dominates and there is no y-vs--y
# asymmetry. The triggers below sit at t'=0.25, 0.50, 0.75 along the
# usable t-band [0.0, 1.0].
ROAD_POLY = [(0.10, 0.45), (0.90, 0.45), (0.90, 0.55), (0.10, 0.55)]
ROAD_TRIGGERS = [0.25, 0.50, 0.75]


def _road_planner(triggers=None, t_usable=(0.0, 1.0), cooldown=2) -> SnapPlanner:
    cfg = SnapPlannerConfig(
        post_fire_cooldown_frames=cooldown,
        road_gate=RoadGateConfig(
            polygon_frac=ROAD_POLY,
            trigger_t_prime=triggers if triggers is not None else ROAD_TRIGGERS,
            t_usable_frac=t_usable,
        ),
    )
    return SnapPlanner(FW, FH, cfg)


def _bbox_at(
    cx: float, cy: float, w: float = 300.0, h: float = 160.0
) -> tuple[float, float, float, float]:
    """Bbox sized for ~10% area-frac at 896x512 -- safely above the
    default 5% area_threshold_frac so it doesn't get gated away."""
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def test_road_gate_geometry_smoke() -> None:
    """Sanity: the polygon centroid is in the middle of the frame and
    the principal axis points along +x because the stripe is wide."""
    cfg = RoadGateConfig(polygon_frac=ROAD_POLY, trigger_t_prime=ROAD_TRIGGERS)
    gate = RoadGate.from_config(cfg, FW, FH)
    assert abs(gate.axis_x) > abs(gate.axis_y)
    # Centroid roughly at frame centre.
    assert abs(gate.centroid_x - FW * 0.5) < 5
    assert abs(gate.centroid_y - FH * 0.5) < 5
    # Polygon point on the centre of the stripe sits at t' ~= 0.5.
    tp_mid = gate.t_prime(FW * 0.5, FH * 0.5)
    assert tp_mid is not None
    assert abs(tp_mid - 0.5) < 0.02


def test_road_gate_rejects_point_outside_polygon() -> None:
    cfg = RoadGateConfig(polygon_frac=ROAD_POLY, trigger_t_prime=ROAD_TRIGGERS)
    gate = RoadGate.from_config(cfg, FW, FH)
    # Top-left corner of frame -- well outside the central stripe.
    assert not gate.contains(20.0, 20.0)


def test_the_axis_is_the_long_direction_of_any_road() -> None:
    """Checked against numpy's own eigenvectors, on 300 roads traced at random.
    The axis points down the picture, towards the camera, and the road runs
    from 0 at its far end to 1 at its near end."""
    rng = random.Random(5)
    flipped = 0
    for _ in range(300):
        polygon = [(rng.random(), rng.random()) for _ in range(rng.randint(3, 8))]
        gate = RoadGate.from_config(
            RoadGateConfig(polygon_frac=polygon, trigger_t_prime=[0.5]), FW, FH
        )
        points = np.array(polygon) * (FW, FH)
        assert gate.polygon_px == [tuple(p) for p in points]
        assert (gate.centroid_x, gate.centroid_y) == pytest.approx(points.mean(axis=0))
        _values, vectors = np.linalg.eigh(np.cov(points.T, bias=True))
        longest = vectors[:, 1]
        if longest[1] < 0:
            longest, flipped = -longest, flipped + 1
        assert (gate.axis_x, gate.axis_y) == pytest.approx(tuple(longest), abs=1e-6)
        along = (points - points.mean(axis=0)) @ longest
        assert (gate.t_min_raw, gate.t_max_raw) == pytest.approx((along.min(), along.max()))
        ends = [gate.t_norm(*p) for p in points]
        assert (min(ends), max(ends)) == pytest.approx((0.0, 1.0))  # type: ignore[type-var]
    assert 50 < flipped < 250  # both ways round were tried


@pytest.mark.parametrize(
    ("polygon", "axis"),
    [
        (ROAD_POLY, (1.0, 0.0)),
        ([(0.45, 0.1), (0.55, 0.1), (0.55, 0.9), (0.45, 0.9)], (0.0, 1.0)),
    ],
)
def test_a_road_along_an_edge_of_the_picture(
    polygon: list[tuple[float, float]], axis: tuple[float, float]
) -> None:
    gate = RoadGate.from_config(RoadGateConfig(polygon_frac=polygon, trigger_t_prime=[0.5]), FW, FH)
    assert (gate.axis_x, gate.axis_y) == pytest.approx(axis, abs=1e-9)


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"polygon_frac": ROAD_POLY[:2]}, "road polygon needs at least 3 vertices"),
        ({"trigger_t_prime": []}, "road gate has no triggers"),
        (
            {"trigger_directions": ["both"]},
            "trigger_directions length must match trigger_t_prime length (1 vs 2)",
        ),
        (
            {"trigger_directions": ["both", "up"]},
            "invalid trigger direction 'up'; expected one of ('forward', 'reverse', 'both')",
        ),
        (
            {"t_usable_frac": (0.5, 0.5)},
            "t_usable_frac must satisfy 0 <= lo < hi <= 1, got (0.5, 0.5)",
        ),
        (
            {"t_usable_frac": (-0.1, 0.5)},
            "t_usable_frac must satisfy 0 <= lo < hi <= 1, got (-0.1, 0.5)",
        ),
        (
            {"pipeline_t_usable_by_direction": {"both": (0.1, 0.2)}},
            "pipeline_t_usable_by_direction key must be 'forward' or 'reverse', got 'both'",
        ),
        (
            {"pipeline_t_usable_by_direction": {"forward": 0.3}},
            "pipeline_t_usable_by_direction['forward'] must be a [lo, hi] pair, got 0.3",
        ),
        (
            {"pipeline_t_usable_by_direction": {"reverse": (0.3,)}},
            "pipeline_t_usable_by_direction['reverse'] must be a [lo, hi] pair, got (0.3,)",
        ),
        (
            {"pipeline_t_usable_by_direction": {"reverse": ("a", "b")}},
            "pipeline_t_usable_by_direction['reverse'] must be a [lo, hi] pair, got ('a', 'b')",
        ),
        (
            {"pipeline_t_usable_by_direction": {"forward": (0.1, 0.2), "reverse": (0.5, 1.1)}},
            "pipeline_t_usable_by_direction['reverse'] must satisfy 0 <= lo < hi <= 1, "
            "got (0.5, 1.1)",
        ),
    ],
)
def test_a_road_gate_that_makes_no_sense_is_refused(wrong: dict, message: str) -> None:
    settings = {"polygon_frac": ROAD_POLY, "trigger_t_prime": [0.25, 0.75], **wrong}
    with pytest.raises(ValueError) as raised:
        RoadGate.from_config(RoadGateConfig(**settings), FW, FH)
    assert str(raised.value) == message


def test_the_gates_settings_are_kept_as_given() -> None:
    gate = RoadGate.from_config(
        RoadGateConfig(
            polygon_frac=ROAD_POLY,
            trigger_t_prime=[0.25, 0.75],
            trigger_directions=["forward", "reverse"],
            t_usable_frac=(0.1, 0.45),
            pipeline_t_usable_by_direction={"forward": [0.1, 0.2], "reverse": [0.3, 0.6]},  # type: ignore[dict-item]
        ),
        FW,
        FH,
    )
    assert (gate.t_usable_lo, gate.t_usable_hi) == (0.1, 0.45)
    assert gate.triggers_t_prime == (0.25, 0.75)
    assert gate.trigger_directions == ("forward", "reverse")
    assert (gate.pipeline_band_forward, gate.pipeline_band_reverse) == ((0.1, 0.2), (0.3, 0.6))
    one = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=[0.5],
        pipeline_t_usable_by_direction={"reverse": (0.3, 0.6)},
    )
    gate = RoadGate.from_config(one, FW, FH)
    assert (gate.pipeline_band_forward, gate.pipeline_band_reverse) == (None, (0.3, 0.6))


def test_left_to_right_traversal_fires_three_trigger_crossings() -> None:
    """A track moving along +x through the road stripe should fire
    each trigger exactly once, in order T0 -> T1 -> T2."""
    p = _road_planner()
    fires: list[tuple[int, float, SnapDecision]] = []
    # Cross from cx ~ left edge of road to cx ~ right edge of road.
    # 30 frames of 25 px steps covers x=150..875 -- well across the stripe.
    for f in range(30):
        cx = 150 + f * 25
        cy = FH * 0.5
        d = p.consider(1, _bbox_at(cx, cy), f, sharpness=200.0)
        if d.should_fire:
            fires.append((f, cx, d))

    assert len(fires) == 3
    assert [d.reason for _, _, d in fires] == ["trigger_crossing"] * 3
    assert [d.snap_index for _, _, d in fires] == [1, 2, 3]
    # Fire x-coords should be monotonically increasing.
    xs = [cx for _, cx, _ in fires]
    assert xs == sorted(xs)


def test_right_to_left_traversal_also_fires_three_crossings() -> None:
    """Same stripe, opposite direction: triggers fire T2 -> T1 -> T0."""
    p = _road_planner()
    fires = []
    for f in range(30):
        cx = 870 - f * 25
        d = p.consider(2, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires.append((f, cx, d))

    assert len(fires) == 3
    xs = [cx for _, cx, _ in fires]
    assert xs == sorted(xs, reverse=True)


def test_track_outside_polygon_never_fires() -> None:
    """Bbox centre stays in the top strip of the frame, well above the
    road polygon. No triggers should fire."""
    p = _road_planner()
    for f in range(30):
        cx = 150 + f * 25
        d = p.consider(3, _bbox_at(cx, FH * 0.1), f, sharpness=200.0)
        assert d.should_fire is False
        assert d.reason == "outside_road_polygon"


def test_repeat_crossings_of_same_trigger_only_fire_once() -> None:
    """A track that walks past trigger T1, reverses, walks back, then
    forward again should only fire T1 a single time."""
    p = _road_planner()
    # Forward across all three triggers -> fires T0, T1, T2.
    xs_fwd = [150 + f * 25 for f in range(30)]
    # Then reverse back through them.
    xs_back = [875 - f * 25 for f in range(30)]
    xs_fwd2 = [150 + f * 25 for f in range(30)]
    fires = 0
    for f, cx in enumerate(xs_fwd + xs_back + xs_fwd2):
        d = p.consider(4, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires += 1
    assert fires == 3, f"expected exactly 3 fires across out-back-out, got {fires}"


def test_track_inside_polygon_but_never_crossing_any_trigger() -> None:
    """A track that wiggles between T0 and T1 (never crossing either)
    should produce zero fires."""
    p = _road_planner()
    # cx oscillates between t'=0.30 and t'=0.45 -- both inside the
    # gate but strictly between trigger 0 (0.25) and trigger 1 (0.50).
    gate = p.road_gate
    assert gate is not None

    # Convert target t' values back to image x by inverting the linear map.
    def x_for_tp(tp: float) -> float:
        return FW * (0.10 + 0.80 * tp)

    fires = 0
    for f in range(40):
        cx = x_for_tp(0.30 if f % 2 == 0 else 0.45)
        d = p.consider(5, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires += 1
    assert fires == 0


def test_t_usable_clip_excludes_distant_tip() -> None:
    """With t_usable_frac=(0.2, 0.8), a track entering the polygon
    while still in the clipped distant-tip band should not register
    any crossings until it enters the usable band."""
    p = _road_planner(triggers=[0.5], t_usable=(0.2, 0.8))
    fires = 0
    # cx sweeps from the polygon's left edge (at orig t'=0) into the
    # usable band -- the single trigger at usable-t'=0.5 sits at
    # orig-t'=0.5 (the polygon centre), unchanged.
    for f in range(30):
        cx = 150 + f * 25
        d = p.consider(6, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires += 1
    assert fires == 1


def test_blur_gate_in_road_mode_holds_trigger_for_later_fire() -> None:
    """If sharpness fails the gate when a trigger would otherwise fire,
    the trigger stays un-fired so a subsequent sharper frame can take it."""
    cfg = SnapPlannerConfig(
        post_fire_cooldown_frames=0,
        min_sharpness=80.0,
        road_gate=RoadGateConfig(polygon_frac=ROAD_POLY, trigger_t_prime=[0.5]),
    )
    p = SnapPlanner(FW, FH, cfg)
    # First sample inside the gate (no crossing possible -- prev=None).
    d0 = p.consider(7, _bbox_at(200, FH * 0.5), 0, sharpness=200.0)
    assert d0.should_fire is False
    # Cross the trigger but with bad sharpness -> blur_gate.
    d1 = p.consider(7, _bbox_at(700, FH * 0.5), 1, sharpness=10.0)
    assert d1.reason == "blur_gate"
    # Step further along, still in gate, sharp this time. Even though
    # the trigger was technically already passed, the previous sample
    # was rejected so prev_t_prime was never advanced past it -- the
    # crossing remains detectable.
    d2 = p.consider(7, _bbox_at(750, FH * 0.5), 2, sharpness=200.0)
    assert d2.should_fire is True
    assert d2.reason == "trigger_crossing"


def test_a_box_too_small_to_fire_leaves_the_trigger_for_a_larger_one() -> None:
    """Below ``area_threshold_frac`` a crossing is not taken, and the
    previous position is held, so the next large enough box fires it."""
    p = _road_planner(triggers=[0.5])
    p.consider(8, _bbox_at(200, FH * 0.5), 0, sharpness=200.0)
    # 60x60 is 0.8 % of the frame, well under the 5 % threshold.
    small = p.consider(8, _bbox_at(700, FH * 0.5, w=60.0, h=60.0), 1, sharpness=200.0)
    assert (small.should_fire, small.reason) == (False, "ineligible")
    large = p.consider(8, _bbox_at(720, FH * 0.5), 2, sharpness=200.0)
    assert (large.should_fire, large.reason) == (True, "trigger_crossing")


@pytest.mark.parametrize(
    "gap", [(450.0, FH * 0.1), (100.0, FH * 0.5)], ids=["off the road", "off the usable band"]
)
def test_a_trigger_passed_out_of_sight_of_the_gate_does_not_fire(gap: tuple[float, float]) -> None:
    """A crossing needs two samples in a row inside the band. A track that was
    elsewhere in between starts afresh."""
    p = _road_planner(triggers=[0.5], t_usable=(0.2, 0.8))
    places = [(300.0, FH * 0.5), gap, (600.0, FH * 0.5)]
    fired = [
        p.consider(12, _bbox_at(*at), f, sharpness=200.0).should_fire for f, at in enumerate(places)
    ]
    assert fired == [False, False, False]


def test_triggers_passed_in_one_step_fire_one_at_a_time_after_the_cooldown() -> None:
    """A fast car can pass all three triggers between two frames. Each still
    fires once, and never two within ``post_fire_cooldown_frames``."""
    p = _road_planner(cooldown=5)
    p.consider(9, _bbox_at(150, FH * 0.5), 0, sharpness=200.0)
    fired = [
        f
        for f in range(1, 30)
        if p.consider(9, _bbox_at(790, FH * 0.5), f, sharpness=200.0).should_fire
    ]
    assert fired == [1, 6, 11]


def test_forgetting_a_track_clears_what_it_has_fired() -> None:
    p = _road_planner(triggers=[0.5])

    def drive_past() -> bool:
        p.consider(10, _bbox_at(200, FH * 0.5), 0, sharpness=200.0)
        return p.consider(10, _bbox_at(700, FH * 0.5), 1, sharpness=200.0).should_fire

    assert drive_past()
    assert not drive_past()  # this track has had its one snap here
    p.forget(10)
    assert p.track_pipeline_stats(10) is None
    assert drive_past()


def test_without_a_road_gate_no_trigger_ever_fires() -> None:
    """The gate is what says where to snap. (The door path needs none: the
    door tests below run without one.)"""
    p = SnapPlanner(FW, FH)
    assert p.road_gate is None
    for f in range(50):
        d = p.consider(11, _bbox_at(50 + f * 18, FH * 0.5), f, sharpness=200.0)
        assert (d.should_fire, d.reason) == (False, "out_of_gate")


# ----------------------------------------------------------------------
# Asymmetric (direction-tagged) triggers
#
# The synthetic ROAD_POLY is a horizontal stripe, so the principal axis
# points along +x and "forward" motion (increasing t') corresponds to
# left-to-right travel in image coords. "reverse" is right-to-left.

ASYM_TRIGGERS = [0.25, 0.50, 0.75]


def _asym_planner(
    directions: list, triggers: list[float] | None = None, cooldown: int = 2
) -> SnapPlanner:
    cfg = SnapPlannerConfig(
        post_fire_cooldown_frames=cooldown,
        road_gate=RoadGateConfig(
            polygon_frac=ROAD_POLY,
            trigger_t_prime=triggers if triggers is not None else ASYM_TRIGGERS,
            t_usable_frac=(0.0, 1.0),
            trigger_directions=directions,
        ),
    )
    return SnapPlanner(FW, FH, cfg)


def test_forward_only_trigger_fires_on_left_to_right_motion() -> None:
    """All triggers tagged "forward". L-to-R traversal fires all three;
    R-to-L traversal fires none."""
    p_lr = _asym_planner(["forward", "forward", "forward"])
    fires_lr = 0
    for f in range(30):
        cx = 150 + f * 25
        d = p_lr.consider(100, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires_lr += 1
    assert fires_lr == 3

    p_rl = _asym_planner(["forward", "forward", "forward"])
    fires_rl = 0
    for f in range(30):
        cx = 870 - f * 25
        d = p_rl.consider(101, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires_rl += 1
    assert fires_rl == 0


def test_reverse_only_trigger_fires_on_right_to_left_motion() -> None:
    """Symmetric to the forward-only case but for "reverse" tags."""
    p_lr = _asym_planner(["reverse", "reverse", "reverse"])
    fires_lr = 0
    for f in range(30):
        cx = 150 + f * 25
        d = p_lr.consider(102, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires_lr += 1
    assert fires_lr == 0

    p_rl = _asym_planner(["reverse", "reverse", "reverse"])
    fires_rl = 0
    for f in range(30):
        cx = 870 - f * 25
        d = p_rl.consider(103, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            fires_rl += 1
    assert fires_rl == 3


def test_mixed_directions_each_direction_picks_up_only_its_own_plus_both() -> None:
    """Mix one forward, one both, one reverse. L-to-R sees fwd + both;
    R-to-L sees rev + both. Neither direction can fire the other's."""
    directions = ["forward", "both", "reverse"]

    p_lr = _asym_planner(directions)
    fires_lr: list[tuple[float, int]] = []
    for f in range(30):
        cx = 150 + f * 25
        d = p_lr.consider(104, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            assert d.snap_index is not None
            fires_lr.append((cx, d.snap_index))
    # Forward sweep: should fire trigger 0 (forward, t'=0.25) then
    # trigger 1 (both, t'=0.50). Trigger 2 is reverse-only -> skipped.
    assert len(fires_lr) == 2
    assert [idx for _, idx in fires_lr] == [1, 2]

    p_rl = _asym_planner(directions)
    fires_rl: list[tuple[float, int]] = []
    for f in range(30):
        cx = 870 - f * 25
        d = p_rl.consider(105, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            assert d.snap_index is not None
            fires_rl.append((cx, d.snap_index))
    # Reverse sweep: trigger 2 (reverse, t'=0.75) then trigger 1 (both,
    # t'=0.50). Trigger 0 is forward-only -> skipped.
    assert len(fires_rl) == 2
    assert [idx for _, idx in fires_rl] == [1, 2]


def test_directions_default_to_both_when_omitted() -> None:
    """Omitting trigger_directions must preserve pre-feature behaviour:
    every trigger fires in either direction. Exercises the default path
    through RoadGate.from_config without breaking existing configs."""
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=ASYM_TRIGGERS,
        # trigger_directions deliberately omitted
    )
    gate = RoadGate.from_config(cfg, FW, FH)
    assert gate.trigger_directions == ("both", "both", "both")


def test_invalid_direction_string_raises() -> None:
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=[0.5],
        trigger_directions=["sideways"],  # type: ignore[list-item]
    )
    with pytest.raises(ValueError, match="invalid trigger direction"):
        RoadGate.from_config(cfg, FW, FH)


def test_trigger_directions_length_mismatch_raises() -> None:
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=[0.25, 0.5, 0.75],
        trigger_directions=["forward", "both"],
    )
    with pytest.raises(ValueError, match="length must match"):
        RoadGate.from_config(cfg, FW, FH)


def test_stationary_frames_never_fire_any_trigger() -> None:
    """When cur_tp == prev_tp (motion has neither forward nor reverse
    sign), no trigger -- including "both" -- should fire. This avoids
    classifying a stationary jitter as either direction."""
    cfg = RoadGateConfig(polygon_frac=ROAD_POLY, trigger_t_prime=[0.5])
    gate = RoadGate.from_config(cfg, FW, FH)
    # prev_tp == cur_tp == trigger value: motion has no direction.
    assert gate.crossings(0.5, 0.5, set()) == []
    # prev_tp == cur_tp slightly past trigger: still no motion, no fire.
    assert gate.crossings(0.6, 0.6, set()) == []


def test_asymmetric_trigger_at_extreme_t_prime_fires_only_in_intended_direction() -> None:
    """Operator's real-world use case: a forward trigger near t'=0 for
    R-to-L *approach* captures (front plate) and a reverse trigger near
    t'=1 for L-to-R *departure* captures (rear plate). Each direction's
    earliest snap must land at the small-bbox / distant end of its own
    motion -- which here means the trigger at the *start* of the motion
    in t' space."""
    # In our test polygon (axis along +x), "forward" = L-to-R, so a
    # forward trigger near t'=0 sits near the *left* edge -- the start
    # of an L-to-R track. A reverse trigger near t'=1 sits near the
    # *right* edge -- the start of an R-to-L track.
    directions = ["forward", "reverse"]
    triggers = [0.10, 0.90]
    # L-to-R: should fire trigger 0 early in the track and skip trigger 1.
    p_lr = _asym_planner(directions, triggers=triggers)
    lr_fires: list[float] = []
    for f in range(30):
        cx = 150 + f * 25
        d = p_lr.consider(106, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            lr_fires.append(cx)
    assert len(lr_fires) == 1
    # Fired near the left of the track.
    assert lr_fires[0] < FW * 0.35, f"forward fire too late: x={lr_fires[0]}"

    # R-to-L: should fire trigger 1 early in the track and skip trigger 0.
    p_rl = _asym_planner(directions, triggers=triggers)
    rl_fires: list[float] = []
    for f in range(30):
        cx = 870 - f * 25
        d = p_rl.consider(107, _bbox_at(cx, FH * 0.5), f, sharpness=200.0)
        if d.should_fire:
            rl_fires.append(cx)
    assert len(rl_fires) == 1
    assert rl_fires[0] > FW * 0.65, f"reverse fire too late: x={rl_fires[0]}"


# ----------------------------------------------------------------------
# Pipeline mode (continuous in-band firing)
#
# Pipeline fires are independent of trigger crossings -- they run while
# the track is anywhere inside the usable t-band, throttled by an
# interval rather than by trigger geometry. Designed to overlap with
# the snapshotter's max_concurrent so the Reolink stays busy.


def _pipeline_planner(
    interval_ms: int,
    *,
    max_per_track: int = 10,
    triggers: list[float] | None = None,
    cooldown: int = 2,
    min_sharpness: float = 0.0,
) -> SnapPlanner:
    """Road-gate planner with pipeline mode enabled. Same polygon as the
    other road-gate tests; triggers are placed at the same defaults so a
    pipeline test can also exercise the trigger path when needed."""
    cfg = SnapPlannerConfig(
        post_fire_cooldown_frames=cooldown,
        min_sharpness=min_sharpness,
        road_gate=RoadGateConfig(
            polygon_frac=ROAD_POLY,
            trigger_t_prime=triggers if triggers is not None else ROAD_TRIGGERS,
            t_usable_frac=(0.0, 1.0),
            pipeline_interval_ms=interval_ms,
            pipeline_max_per_track=max_per_track,
        ),
    )
    return SnapPlanner(FW, FH, cfg)


def test_pipeline_disabled_when_interval_is_zero() -> None:
    """Interval 0 must preserve the trigger-only behaviour: calling
    consider_pipeline returns "out_of_gate" without touching state."""
    p = _pipeline_planner(interval_ms=0)
    d = p.consider_pipeline(
        track_id=200,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
    )
    assert d.should_fire is False
    assert d.reason == "out_of_gate"


def test_pipeline_disabled_when_no_road_gate() -> None:
    """consider_pipeline must be a safe no-op when the planner has no
    road_gate at all -- runtime calls it unconditionally."""
    p = SnapPlanner(FW, FH, SnapPlannerConfig())
    d = p.consider_pipeline(
        track_id=201,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
    )
    assert d.should_fire is False
    assert d.reason == "out_of_gate"


def test_pipeline_fires_on_first_in_band_frame() -> None:
    """A track entering the usable band must get a pipeline fire on
    frame 1 -- no warm-up delay (unlike trigger crossings which need
    two consecutive samples)."""
    p = _pipeline_planner(interval_ms=400)
    d = p.consider_pipeline(
        track_id=210,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
    )
    assert d.should_fire is True
    assert d.reason == "pipeline"
    assert d.snap_index == 1


def test_pipeline_throttles_by_interval() -> None:
    """Two pipeline calls inside the interval window: second is
    throttled. Past the window: second fires."""
    p = _pipeline_planner(interval_ms=400)
    p.consider_pipeline(
        track_id=211,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
    )
    # 200ms later -- inside the window
    d_throttled = p.consider_pipeline(
        track_id=211,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=5,
        wall_ms=1200.0,
    )
    assert d_throttled.should_fire is False
    assert d_throttled.reason == "pipeline_throttled"
    # 401ms after the first -- past the window
    d_fires = p.consider_pipeline(
        track_id=211,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=10,
        wall_ms=1401.0,
    )
    assert d_fires.should_fire is True
    assert d_fires.snap_index == 2


def test_pick_pipeline_interval_falls_back_on_first_frame() -> None:
    """First in-band frame has no previous t' to infer direction from
    -- must fall back to the base interval even when overrides exist."""
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=ROAD_TRIGGERS,
        pipeline_interval_ms=400,
        pipeline_interval_ms_by_direction={"forward": 200, "reverse": 600},
    )
    assert _pick_pipeline_interval(cfg, prev_tp=None, cur_tp=0.3) == 400


def test_pick_pipeline_interval_picks_forward_when_tp_increasing() -> None:
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=ROAD_TRIGGERS,
        pipeline_interval_ms=400,
        pipeline_interval_ms_by_direction={"forward": 200, "reverse": 600},
    )
    assert _pick_pipeline_interval(cfg, prev_tp=0.20, cur_tp=0.25) == 200


def test_pick_pipeline_interval_picks_reverse_when_tp_decreasing() -> None:
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=ROAD_TRIGGERS,
        pipeline_interval_ms=400,
        pipeline_interval_ms_by_direction={"forward": 200, "reverse": 600},
    )
    assert _pick_pipeline_interval(cfg, prev_tp=0.45, cur_tp=0.30) == 600


def test_pick_pipeline_interval_falls_back_when_direction_absent() -> None:
    """Only "forward" overridden -- reverse motion falls back to base."""
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=ROAD_TRIGGERS,
        pipeline_interval_ms=400,
        pipeline_interval_ms_by_direction={"forward": 200},
    )
    assert _pick_pipeline_interval(cfg, prev_tp=0.45, cur_tp=0.30) == 400


def test_pick_pipeline_interval_falls_back_when_override_nonpositive() -> None:
    """A direction key explicitly set to 0 or negative falls back to base
    -- this is the documented "disable override for this direction"
    knob, so an operator can set just one direction without specifying
    the other."""
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=ROAD_TRIGGERS,
        pipeline_interval_ms=400,
        pipeline_interval_ms_by_direction={"forward": 0, "reverse": 600},
    )
    assert _pick_pipeline_interval(cfg, prev_tp=0.20, cur_tp=0.25) == 400


def test_pipeline_per_direction_throttle_fires_earlier_in_forward() -> None:
    """End-to-end: with forward=100ms override and base=400ms, a track
    moving in the forward direction gets its 2nd fire at +101ms (not
    +400ms). The first call always uses base (no prev_tp yet), then the
    next call with motion in either direction picks up the override."""
    # ROAD_POLY is a horizontal strip; t' along x. Figure out which
    # direction (left or right) is "forward" by querying t_prime at
    # two centres so the test isn't axis-orientation-dependent.
    cfg = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=ROAD_TRIGGERS,
        t_usable_frac=(0.0, 1.0),
        pipeline_interval_ms=400,
        pipeline_max_per_track=5,
        pipeline_interval_ms_by_direction={"forward": 100, "reverse": 100},
    )
    p = SnapPlanner(FW, FH, SnapPlannerConfig(road_gate=cfg))
    # Three distinct positions so every frame has a non-zero motion
    # delta (zero delta would fall back to base). Whichever direction
    # the polygon's PCA chose, the override (100ms for both) kicks in.
    p.consider_pipeline(
        track_id=300, bbox=_bbox_at(FW * 0.30, FH * 0.5), frame_idx=0, wall_ms=1000.0
    )
    # Frame 1: motion, but only 80ms since last fire (1000) -- below
    # the 100ms override -> throttled.
    d1 = p.consider_pipeline(
        track_id=300, bbox=_bbox_at(FW * 0.50, FH * 0.5), frame_idx=1, wall_ms=1080.0
    )
    assert d1.should_fire is False
    assert d1.reason == "pipeline_throttled"
    # Frame 2: motion, 230ms since last fire -- above the 100ms
    # override -> fires. Under base (400ms) this would still throttle.
    d2 = p.consider_pipeline(
        track_id=300, bbox=_bbox_at(FW * 0.70, FH * 0.5), frame_idx=2, wall_ms=1230.0
    )
    assert d2.should_fire is True
    assert d2.reason == "pipeline"
    assert d2.snap_index == 2


def test_pipeline_respects_per_track_cap() -> None:
    """After ``pipeline_max_per_track`` fires, further calls return
    pipeline_budget_exhausted regardless of how much time has passed."""
    p = _pipeline_planner(interval_ms=100, max_per_track=3)
    fires = 0
    for i in range(20):
        d = p.consider_pipeline(
            track_id=212,
            bbox=_bbox_at(FW * 0.5, FH * 0.5),
            frame_idx=i,
            # wall_ms steps by 150ms so the interval throttle doesn't bite.
            wall_ms=1000.0 + i * 150.0,
        )
        if d.should_fire:
            fires += 1
        else:
            assert d.reason in ("pipeline_throttled", "pipeline_budget_exhausted")
    assert fires == 3


def test_pipeline_rejects_outside_polygon() -> None:
    """Bbox centre outside the road polygon must not fire pipeline."""
    p = _pipeline_planner(interval_ms=400)
    d = p.consider_pipeline(
        track_id=213,
        bbox=_bbox_at(FW * 0.5, FH * 0.05),  # top strip, outside polygon
        frame_idx=0,
        wall_ms=1000.0,
    )
    assert d.should_fire is False
    assert d.reason == "outside_road_polygon"


def test_pipeline_rejects_outside_usable_t_band() -> None:
    """Bbox inside polygon but outside the usable t-band must not fire."""
    p = _pipeline_planner(interval_ms=400, triggers=[0.5])
    # Reconstruct with a narrowed band that excludes the centre.
    p = SnapPlanner(
        FW,
        FH,
        SnapPlannerConfig(
            road_gate=RoadGateConfig(
                polygon_frac=ROAD_POLY,
                trigger_t_prime=[0.5],
                t_usable_frac=(0.0, 0.1),  # narrow band at far-left only
                pipeline_interval_ms=400,
            ),
        ),
    )
    # Bbox at the centre of the frame projects to t' well outside [0.0, 0.1].
    d = p.consider_pipeline(
        track_id=214,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
    )
    assert d.should_fire is False
    assert d.reason == "out_of_gate"


def test_pipeline_ignores_area_threshold() -> None:
    """A bbox too small to satisfy the trigger-path area gate must still
    produce a pipeline fire -- the 4K main snap is useful even when the
    sub-stream bbox is tiny ("distant snap at 4K")."""
    p = _pipeline_planner(interval_ms=400)
    # 30x30 = 900 px^2 / (896*512) ~= 0.2% area, well under the 5%
    # area_threshold_frac that gates trigger fires.
    tiny = (FW * 0.5 - 15, FH * 0.5 - 15, FW * 0.5 + 15, FH * 0.5 + 15)
    d = p.consider_pipeline(track_id=215, bbox=tiny, frame_idx=0, wall_ms=1000.0)
    assert d.should_fire is True
    assert d.reason == "pipeline"


def test_pipeline_blur_gate_suppresses_fire() -> None:
    """``min_sharpness`` applies to pipeline fires too -- a too-blurry
    crop is skipped (no fire, no state change beyond throttling)."""
    p = _pipeline_planner(interval_ms=400, min_sharpness=100.0)
    d = p.consider_pipeline(
        track_id=216,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
        sharpness=20.0,  # well below the gate
    )
    assert d.should_fire is False
    assert d.reason == "blur_gate"


def test_pipeline_and_trigger_share_unique_snap_indexes() -> None:
    """Calling consider() (trigger fire) and consider_pipeline() (pipe
    fire) on the same track must produce distinct snap_index values
    so the _main_N.jpg filenames never collide."""
    p = _pipeline_planner(interval_ms=400)
    # Frame 0: pipeline fires (snap_index=1). consider() sets prev_t_prime.
    d_consider_f0 = p.consider(300, _bbox_at(200, FH * 0.5), 0, sharpness=200.0)
    assert d_consider_f0.should_fire is False  # first frame just sets prev_tp
    d_pipe_f0 = p.consider_pipeline(
        track_id=300,
        bbox=_bbox_at(200, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
    )
    assert d_pipe_f0.should_fire is True
    assert d_pipe_f0.snap_index == 1

    # Frame 1: consider() crosses the t'=0.25 trigger (cx 200 -> 275
    # spans t' ~0.154 -> ~0.259). Pipeline does NOT fire again -- the
    # interval throttle still applies and the call site in process_frame
    # would skip it (we don't even need to call it here to prove the
    # ordering invariant).
    d_consider_f1 = p.consider(300, _bbox_at(275, FH * 0.5), 1, sharpness=200.0)
    # Pipeline fire bumped st.pipeline_fires=1; trigger fire bumps
    # st.fires_committed=1; snap_index = 1 + 1 = 2.
    assert d_consider_f1.should_fire is True
    assert d_consider_f1.reason == "trigger_crossing"
    assert d_consider_f1.snap_index == 2


def test_pipeline_resets_in_band_span_on_exit() -> None:
    """A track that leaves the polygon and returns has its first-fire
    behaviour preserved (still respects the interval throttle), but
    time_in_band_ms accumulates only the contiguous in-band span."""
    p = _pipeline_planner(interval_ms=400)
    # Enter band at t=1000, fire.
    p.consider_pipeline(
        track_id=400,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=0,
        wall_ms=1000.0,
    )
    # Exit band at t=1500.
    p.consider_pipeline(
        track_id=400,
        bbox=_bbox_at(FW * 0.5, FH * 0.05),  # top strip, outside polygon
        frame_idx=5,
        wall_ms=1500.0,
    )
    # Re-enter band at t=2000.
    p.consider_pipeline(
        track_id=400,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=10,
        wall_ms=2000.0,
    )
    # Last seen, still in band, at t=2300.
    p.consider_pipeline(
        track_id=400,
        bbox=_bbox_at(FW * 0.5, FH * 0.5),
        frame_idx=13,
        wall_ms=2300.0,
    )
    # Accumulated 500ms (first span) + 300ms (the open span ends where the
    # track was last seen, whenever the question is asked) = 800ms.
    # Re-entry was 1000ms after the first fire so the throttle window had
    # cleared -- both fires counted.
    stats = p.track_pipeline_stats(400)
    assert stats is not None
    assert abs(float(stats["time_in_band_ms"]) - 800.0) < 1e-6
    assert int(stats["pipeline_fires"]) == 2


def test_track_pipeline_stats_returns_none_for_unknown_track() -> None:
    p = _pipeline_planner(interval_ms=400)
    assert p.track_pipeline_stats(999) is None


# ----------------------------------------------------------------------
# Pipeline per-direction firing bands (pipeline_t_usable_by_direction).
#
# Motivation: the 2026-06-11 band re-analysis -- the two directions read
# best at OPPOSITE ends of the road (R->L far, L->R near), so a single
# direction-blind band wastes ~half of each direction's snap budget.


def _band_planner(
    by_direction: dict[str, tuple[float, float]] | None,
    t_usable: tuple[float, float] = (0.0, 1.0),
) -> SnapPlanner:
    cfg = SnapPlannerConfig(
        road_gate=RoadGateConfig(
            polygon_frac=ROAD_POLY,
            trigger_t_prime=[0.99],
            t_usable_frac=t_usable,
            pipeline_interval_ms=1,  # throttle never the limiter here
            pipeline_max_per_track=100,
            pipeline_t_usable_by_direction=by_direction,
        ),
    )
    return SnapPlanner(FW, FH, cfg)


def _t_to_x(t: float) -> float:
    """Invert the stripe's t_norm: pixel x for an absolute t value.
    The stripe spans x-frac 0.10..0.90, so t-range is x 89.6..806.4."""
    return 89.6 + t * 716.8


def test_pipeline_forward_band_gates_fires_to_far_zone() -> None:
    """With a forward band [0, 0.25], a +x track collects pipeline
    fires only while t_norm is inside that band; later frames are
    out_of_gate even though they'd sit inside the base band."""
    p = _band_planner({"forward": (0.0, 0.25)})
    fired_ts: list[float] = []
    reasons: list[str] = []
    for f, t in enumerate([0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.70]):
        d = p.consider_pipeline(
            track_id=300,
            bbox=_bbox_at(_t_to_x(t), FH * 0.5),
            frame_idx=f,
            wall_ms=1000.0 * (f + 1),
        )
        reasons.append(d.reason)
        if d.should_fire:
            fired_ts.append(t)
    # Frame 0 fires under the base band (direction unknown yet); every
    # in-band forward frame after it fires too; nothing past t=0.25.
    assert fired_ts == [0.05, 0.10, 0.15, 0.20]
    assert reasons[-3:] == ["out_of_gate"] * 3


def test_pipeline_reverse_band_extends_beyond_base_band() -> None:
    """A reverse band may sit OUTSIDE the base usable band: a -x track
    entering the near zone fires there once its direction is known,
    while a +x (forward) track at the same positions gets nothing."""
    p = _band_planner({"reverse": (0.5, 0.9)}, t_usable=(0.0, 0.5))
    ts_rev = [0.95, 0.85, 0.75, 0.65, 0.55, 0.45]
    fires_rev: list[float] = []
    reasons_rev: list[str] = []
    for f, t in enumerate(ts_rev):
        d = p.consider_pipeline(
            track_id=301,
            bbox=_bbox_at(_t_to_x(t), FH * 0.5),
            frame_idx=f,
            wall_ms=1000.0 * (f + 1),
        )
        reasons_rev.append(d.reason)
        if d.should_fire:
            fires_rev.append(t)
    # Frame 0: direction unknown, t=0.95 outside the base band -> no
    # fire, but the sample seeds direction detection for frame 1.
    assert reasons_rev[0] == "out_of_gate"
    assert fires_rev == [0.85, 0.75, 0.65, 0.55]
    # t=0.45 is inside the BASE band, but the reverse override replaces
    # the base band entirely for reverse-moving tracks.
    assert reasons_rev[-1] == "out_of_gate"

    # Forward track at the same far-side positions: no forward override
    # configured, so the base band (0, 0.5) gates everything away.
    fires_fwd = 0
    for f, t in enumerate([0.55, 0.65, 0.75, 0.85]):
        d = p.consider_pipeline(
            track_id=302,
            bbox=_bbox_at(_t_to_x(t), FH * 0.5),
            frame_idx=f,
            wall_ms=1000.0 * (f + 1),
        )
        fires_fwd += int(d.should_fire)
    assert fires_fwd == 0


def test_pipeline_uses_the_base_band_while_a_car_stands_still() -> None:
    """Standing still tells nothing about where it is going."""
    p = _band_planner({"forward": (0.1, 0.2), "reverse": (0.8, 0.9)}, t_usable=(0.3, 0.6))
    box = _bbox_at(_t_to_x(0.5), FH * 0.5)
    decisions = [p.consider_pipeline(1, box, f, wall_ms=1000.0 * (f + 1)) for f in range(3)]
    assert [d.reason for d in decisions] == ["pipeline"] * 3


def test_pipeline_band_validation_errors() -> None:
    bad_key = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=[0.5],
        pipeline_t_usable_by_direction={"sideways": (0.1, 0.2)},
    )
    with pytest.raises(ValueError, match="sideways"):
        RoadGate.from_config(bad_key, FW, FH)

    bad_range = RoadGateConfig(
        polygon_frac=ROAD_POLY,
        trigger_t_prime=[0.5],
        pipeline_t_usable_by_direction={"forward": (0.6, 0.4)},
    )
    with pytest.raises(ValueError, match="lo < hi"):
        RoadGate.from_config(bad_range, FW, FH)


def test_pipeline_base_band_unchanged_without_overrides() -> None:
    """No per-direction config: out-of-band frames are out_of_gate and
    base-band re-entry fires again -- the pre-feature shape."""
    p = _band_planner(None, t_usable=(0.2, 0.6))
    seq = [(0.1, False), (0.3, True), (0.5, True), (0.7, False), (0.5, True)]
    for f, (t, expect) in enumerate(seq):
        d = p.consider_pipeline(
            track_id=303,
            bbox=_bbox_at(_t_to_x(t), FH * 0.5),
            frame_idx=f,
            wall_ms=1000.0 * (f + 1),
        )
        assert d.should_fire is expect, f"t={t}: {d.reason}"


# ----------------------------------------------------------------------
# Door-zone snapping (consider_door).
#
# The door sits OUTSIDE the road polygon, so the trigger and pipeline
# paths both reject it -- measured on session_20260717_144655, someone
# answering the door banked zero 4K snaps. Identity work needs the 4K
# view (a sub-stream crop carries a ~40-60 px oblique face; the 4K snap
# at door range gives ~130-200 px), so this is its own firing path.

_DOOR_ZONE = DoorZone(polygon_frac=[[0.76, 0.0], [1.0, 0.0], [1.0, 1.0], [0.76, 1.0]])

# Planner frame is 896x512 (the live sub-stream). A bbox centred at
# x=0.9 of the width sits inside the zone; x=0.4 is mid-road.
_IN_DOOR_BBOX = (790.0, 200.0, 822.0, 300.0)
_MID_ROAD_BBOX = (340.0, 200.0, 372.0, 300.0)


def _door_planner(**kw: object) -> SnapPlanner:
    return SnapPlanner(frame_width=896, frame_height=512, door_zone=_DOOR_ZONE, **kw)  # type: ignore[arg-type]


def test_door_fires_for_a_person_in_the_zone() -> None:
    planner = _door_planner()
    dec = planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=1000.0, is_person=True)
    assert dec.should_fire
    assert dec.reason == "door"
    assert dec.snap_index == 1


def test_door_ignores_non_persons() -> None:
    """A car at the frame edge must not burn door snaps."""
    planner = _door_planner()
    dec = planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=1000.0, is_person=False)
    assert not dec.should_fire
    assert dec.reason == "out_of_gate"


def test_door_ignores_people_outside_the_zone() -> None:
    planner = _door_planner()
    dec = planner.consider_door(1, _MID_ROAD_BBOX, wall_ms=1000.0, is_person=True)
    assert not dec.should_fire
    assert dec.reason == "out_of_gate"


def test_door_is_off_without_a_zone() -> None:
    planner = SnapPlanner(frame_width=896, frame_height=512)
    dec = planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=1000.0, is_person=True)
    assert not dec.should_fire


def test_door_throttles_within_the_interval() -> None:
    planner = _door_planner(door_interval_ms=700.0)
    assert planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=1000.0, is_person=True).should_fire
    gated = planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=1300.0, is_person=True)
    assert not gated.should_fire
    assert gated.reason == "door_throttled"
    assert planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=1800.0, is_person=True).should_fire


def test_door_respects_the_per_track_budget() -> None:
    planner = _door_planner(door_interval_ms=100.0, door_max_per_track=2)
    wall = 0.0
    for _ in range(2):
        wall += 500.0
        assert planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=wall, is_person=True).should_fire
    wall += 500.0
    spent = planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=wall, is_person=True)
    assert not spent.should_fire
    assert spent.reason == "door_budget_exhausted"


def test_door_snap_index_does_not_collide_with_other_paths() -> None:
    """Door fires share the per-track filename ordinal with trigger and
    pipeline fires, so an index must never be reused."""
    planner = _door_planner(door_interval_ms=100.0)
    seen = set()
    wall = 0.0
    for _ in range(3):
        wall += 500.0
        dec = planner.consider_door(7, _IN_DOOR_BBOX, wall_ms=wall, is_person=True)
        assert dec.snap_index not in seen
        seen.add(dec.snap_index)
    assert seen == {1, 2, 3}


# ----------------------------------------------------------------------
# Approach-band snaps.
#
# Measured on the 2026-07-20 door trips: in-zone snaps land ~0.05-0.10
# LATE for an arrival (subject has stopped, facing the door) and 0.08-
# 0.35 EARLY for a departure (walking away from the lens). 13 in-zone
# snaps produced no usable faces. Firing before the door, only while
# closing on it, is what puts a shot where the subject still faces the
# camera.


# Approaching x positions in an 896-wide frame: 0.55 and 0.60.
def _approach_bbox(x_frac: float) -> tuple[float, float, float, float]:
    cx = x_frac * 896
    return (cx - 16, 200.0, cx + 16, 300.0)


def test_approach_fires_when_closing_on_the_door() -> None:
    planner = _door_planner()
    # First frame establishes direction; the second is the approach.
    planner.consider_door(1, _approach_bbox(0.55), wall_ms=0.0, is_person=True)
    dec = planner.consider_door(1, _approach_bbox(0.60), wall_ms=500.0, is_person=True)
    assert dec.should_fire
    assert dec.reason == "door_approach"


def test_approach_does_not_fire_when_walking_away() -> None:
    """A departure is unrecoverable -- the subject walks away from the
    lens -- so firing at one only spends the shared HTTP budget."""
    planner = _door_planner()
    planner.consider_door(1, _approach_bbox(0.70), wall_ms=0.0, is_person=True)
    dec = planner.consider_door(1, _approach_bbox(0.62), wall_ms=500.0, is_person=True)
    assert not dec.should_fire


def test_approach_needs_two_frames_to_know_direction() -> None:
    planner = _door_planner()
    dec = planner.consider_door(1, _approach_bbox(0.60), wall_ms=0.0, is_person=True)
    assert not dec.should_fire


def test_approach_band_is_derived_from_the_zone() -> None:
    planner = _door_planner()
    lo, hi = planner.door_approach_band()
    assert hi == pytest.approx(0.76)
    assert lo == pytest.approx(0.50)
    assert planner.door_is_right()


def test_approach_band_flips_for_a_left_hand_door() -> None:
    """Derived from the zone, so an install with the door at the left
    edge gets a band on its right and the opposite motion test."""
    left = DoorZone(polygon_frac=[[0.0, 0.0], [0.2, 0.0], [0.2, 1.0], [0.0, 1.0]])
    planner = SnapPlanner(frame_width=896, frame_height=512, door_zone=left)
    lo, hi = planner.door_approach_band()
    assert not planner.door_is_right()
    assert lo == pytest.approx(0.2)
    assert hi == pytest.approx(0.46)
    planner.consider_door(1, _approach_bbox(0.40), wall_ms=0.0, is_person=True)
    dec = planner.consider_door(1, _approach_bbox(0.30), wall_ms=500.0, is_person=True)
    assert dec.should_fire and dec.reason == "door_approach"


def test_approach_and_zone_budgets_are_separate() -> None:
    """A subject lingering at the door must not starve the face shots."""
    planner = _door_planner(door_approach_max_per_track=2, door_max_per_track=2)
    wall = 0.0
    planner.consider_door(1, _approach_bbox(0.52), wall_ms=wall, is_person=True)
    for x in (0.56, 0.60):
        wall += 500.0
        assert planner.consider_door(1, _approach_bbox(x), wall_ms=wall, is_person=True).should_fire
    wall += 500.0
    spent = planner.consider_door(1, _approach_bbox(0.65), wall_ms=wall, is_person=True)
    assert spent.reason == "door_budget_exhausted"
    # The in-zone budget is untouched by the approach spend.
    wall += 500.0
    assert planner.consider_door(1, _IN_DOOR_BBOX, wall_ms=wall, is_person=True).should_fire


def test_snap_indexes_never_collide_across_approach_and_zone() -> None:
    planner = _door_planner()
    seen, wall = [], 0.0
    planner.consider_door(9, _approach_bbox(0.52), wall_ms=wall, is_person=True)
    for x in (0.56, 0.62):
        wall += 500.0
        d = planner.consider_door(9, _approach_bbox(x), wall_ms=wall, is_person=True)
        if d.should_fire:
            seen.append(d.snap_index)
    for _ in range(2):
        wall += 800.0
        d = planner.consider_door(9, _IN_DOOR_BBOX, wall_ms=wall, is_person=True)
        if d.should_fire:
            seen.append(d.snap_index)
    assert len(seen) == len(set(seen))


def test_approach_ignores_non_persons() -> None:
    planner = _door_planner()
    planner.consider_door(1, _approach_bbox(0.55), wall_ms=0.0, is_person=False)
    dec = planner.consider_door(1, _approach_bbox(0.60), wall_ms=500.0, is_person=False)
    assert not dec.should_fire


# ----------------------------------------------------------------------
# Snap numbers. The number is part of the file's name, so a number given twice
# to one track id is a picture written over. Until 2026-12 the road's snaps left
# the door's out of their count, and an id that came back started at 1 again:
# about 8 % of all the pictures taken were lost, nearly all of them of people.


def _fire(p: SnapPlanner, path: str, track_id: int, turn: int) -> SnapDecision:
    """Have ``path`` fire once for a person. ``turn`` keeps the fires of one
    track apart in time, so that no throttle or cooldown applies."""
    frame, wall_ms = turn * 100, turn * 10_000.0
    if path == "trigger":
        p.consider(track_id, _bbox_at(200, FH * 0.5), frame, sharpness=200.0)
        return p.consider(track_id, _bbox_at(275, FH * 0.5), frame + 1, sharpness=200.0)
    if path == "pipeline":
        return p.consider_pipeline(track_id, _bbox_at(FW * 0.5, FH * 0.5), frame, wall_ms)
    if path == "approach":
        p.consider_door(track_id, _approach_bbox(0.55), wall_ms, is_person=True)
        return p.consider_door(track_id, _approach_bbox(0.60), wall_ms + 100, is_person=True)
    return p.consider_door(track_id, _IN_DOOR_BBOX, wall_ms, is_person=True)


def _road_and_door_planner() -> SnapPlanner:
    return SnapPlanner(FW, FH, _pipeline_planner(interval_ms=400).config, door_zone=_DOOR_ZONE)


def test_every_path_takes_its_numbers_from_one_count() -> None:
    """In whatever order they fire: a person who leaves the house has door
    snaps first and road snaps after them."""
    p = _road_and_door_planner()
    for track_id, order in enumerate(permutations(("trigger", "pipeline", "approach", "door"))):
        fired = [_fire(p, path, track_id, turn) for turn, path in enumerate(order, start=1)]
        assert [d.snap_index for d in fired] == [1, 2, 3, 4], order


def test_an_id_that_comes_back_goes_on_from_its_last_number() -> None:
    """The tracker remembers a lost id for longer than the runtime keeps its
    track open, so an id can come back to a second track. What the first one
    fired is forgotten, but not its numbers: they are the names of its files."""
    p = _road_and_door_planner()
    assert _fire(p, "door", 7, 1).snap_index == 1
    assert _fire(p, "trigger", 7, 2).snap_index == 2
    p.forget(7)
    assert _fire(p, "trigger", 7, 1).snap_index == 3
    assert _fire(p, "door", 7, 2).snap_index == 4
    assert _fire(p, "trigger", 8, 1).snap_index == 1  # each id has its own count
