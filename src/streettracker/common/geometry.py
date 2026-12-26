"""Plane geometry shared by the live runtime and the analysis.

The runtime asks these questions about every track on every frame, and the
analysis about every vehicle in every picture. Plain Python on purpose: for a
handful of numbers it is quicker than NumPy, and it runs anywhere.
"""

from __future__ import annotations

from collections.abc import Sequence


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Whether the point lies inside the closed polygon (even-odd rule).

    Point and vertices share one coordinate system, pixels or fractions. A
    point exactly on an edge can fall on either side of it: the road and the
    door are traced by hand, with a margin."""
    inside = False
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[i - 1]  # the vertex before; the last one for the first
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
    return inside


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """How far two ``(x1, y1, x2, y2)`` boxes overlap: the area they share over
    the area they cover together. 0 apart, 1 for the same box."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
