"""common/geometry.py: the point-in-polygon and box-overlap tests."""

from __future__ import annotations

import pytest

from streettracker.common.geometry import iou, point_in_polygon

_SQUARE = [(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)]
# A chevron: the notch at the top is outside, between two arms that are inside.
_CHEVRON = [(0.0, 0.0), (5.0, 6.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


@pytest.mark.parametrize(
    ("x", "y", "inside"),
    [
        (20, 20, True),
        (11, 29, True),
        (5, 20, False),
        (35, 20, False),
        (20, 5, False),
        (20, 35, False),
    ],
)
def test_point_in_square(x: float, y: float, inside: bool) -> None:
    assert point_in_polygon(x, y, _SQUARE) is inside


@pytest.mark.parametrize(
    ("x", "y", "inside"),
    [(5, 3, False), (1, 3, True), (9, 3, True), (5, 7, True), (11, 3, False), (-1, 3, False)],
)
def test_point_in_a_polygon_with_a_notch(x: float, y: float, inside: bool) -> None:
    assert point_in_polygon(x, y, _CHEVRON) is inside


def test_the_tracing_direction_and_first_vertex_do_not_matter() -> None:
    points = [(x + 0.5, y + 0.25) for x in range(-2, 13) for y in range(-2, 13)]
    expected = [point_in_polygon(x, y, _CHEVRON) for x, y in points]
    assert sum(expected) > 50
    for polygon in (_CHEVRON[::-1], _CHEVRON[2:] + _CHEVRON[:2], [list(v) for v in _CHEVRON]):
        assert [point_in_polygon(x, y, polygon) for x, y in points] == expected


def test_a_point_level_with_a_vertex_or_a_flat_edge() -> None:
    """A ray through a corner must count that corner once, or a whole strip of
    the road would flip to outside."""
    for x, inside in ((20.0, True), (5.0, False), (35.0, False)):
        assert point_in_polygon(x, 10.0, _SQUARE) is inside  # along the top edge
    assert point_in_polygon(5.0, 6.0 + 1e-9, _CHEVRON) is True  # just below the notch's tip


def test_no_polygon_holds_nothing() -> None:
    assert point_in_polygon(0.0, 0.0, []) is False


def test_iou() -> None:
    box = (0.0, 0.0, 10.0, 10.0)
    assert iou(box, box) == 1.0
    assert iou(box, (5, 0, 15, 10)) == iou((5, 0, 15, 10), box) == 1 / 3
    assert iou(box, (2, 2, 7, 6)) == 0.2  # inside it
    assert iou(box, (10, 0, 20, 10)) == 0.0  # touching
    assert iou(box, (50, 50, 60, 60)) == 0.0
    assert iou((3, 3, 3, 3), (3, 3, 3, 3)) == 0.0  # no area at all
