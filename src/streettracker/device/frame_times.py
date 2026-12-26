"""How long frames take, over a whole session.

A session holds millions of frames, so their times can't be kept one by one.
They are counted instead, in steps of a tenth of a millisecond. The summary is
exact to that step, and a session needs a few thousand counts at most.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from itertools import accumulate

_STEPS_PER_MS = 10


class FrameTimes:
    """Where the time of each frame went; ``frame_times`` in ``_meta.json``.

    * ``wait``: from being read off the camera until the tracker started on it.
      Live only: a video file's reader waits for the tracker, so there the
      number would say nothing.
    * ``infer``: the detector and its tracker, whose mean is ``avg_infer_ms``.
    * ``process``: all the work on the frame, ``infer`` included. The tracker
      keeps up with the camera while this is shorter than the time between two
      frames (100 ms at this camera's 10 a second).
    """

    def __init__(self) -> None:
        self._counts: dict[str, Counter[int]] = {}

    def add(self, *, infer_ms: float, process_ms: float, wait_ms: float | None = None) -> None:
        """Count one frame."""
        for part, ms in (("wait", wait_ms), ("infer", infer_ms), ("process", process_ms)):
            if ms is not None:
                self._counts.setdefault(part, Counter())[round(ms * _STEPS_PER_MS)] += 1

    def summary(self) -> dict[str, dict[str, float | int]] | None:
        """``{part: {n, p50_ms, p90_ms, max_ms, mean_ms}}``, or ``None`` before
        the first frame was counted."""
        return {part: _summarise(counts) for part, counts in self._counts.items()} or None


def _summarise(counts: Counter[int]) -> dict[str, float | int]:
    """Nearest-rank percentiles, like ``runtime._percentile_summary``'s."""
    n = counts.total()
    steps = sorted(counts)
    up_to = list(accumulate(counts[s] for s in steps))  # how many took this long or less

    def pct(p: float) -> float:
        return steps[bisect_right(up_to, min(n - 1, int(n * p)))] / _STEPS_PER_MS

    return {
        "n": n,
        "p50_ms": pct(0.5),
        "p90_ms": pct(0.9),
        "max_ms": steps[-1] / _STEPS_PER_MS,
        "mean_ms": round(sum(s * c for s, c in counts.items()) / n / _STEPS_PER_MS, 1),
    }
