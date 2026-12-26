"""Coverage for ``streettracker.device.frame_times``."""

from __future__ import annotations

import random

import pytest

from streettracker.device.frame_times import FrameTimes
from streettracker.device.runtime import _percentile_summary


@pytest.mark.parametrize("n", [1, 2, 9, 10, 11, 5000])
def test_counting_gives_the_same_summary_as_keeping_every_time(n: int) -> None:
    rng = random.Random(n)
    took = [rng.lognormvariate(4.1, 0.3) for _ in range(n)]  # around 60 ms, with a long tail
    times = FrameTimes()
    for ms in took:
        times.add(infer_ms=ms, process_ms=ms + 2.0)
    summary = times.summary()
    assert summary is not None
    counted, exact = summary["infer"], _percentile_summary(took, ms_unit=True)
    # The mean is taken over the rounded times, so it may land on the next tenth.
    assert counted.pop("mean_ms") == pytest.approx(exact.pop("mean_ms"), abs=0.11)
    assert counted == exact


def test_parts_are_kept_apart_and_the_wait_is_optional() -> None:
    times = FrameTimes()
    assert times.summary() is None
    times.add(infer_ms=50.0, process_ms=60.0)
    summary = times.summary()
    assert summary is not None
    assert {part: s["p50_ms"] for part, s in summary.items()} == {"infer": 50.0, "process": 60.0}

    times.add(infer_ms=50.0, process_ms=60.0, wait_ms=0.2)
    summary = times.summary()
    assert summary is not None
    assert {part: s["n"] for part, s in summary.items()} == {"infer": 2, "process": 2, "wait": 1}


def test_a_long_session_needs_few_counts() -> None:
    """100,000 frames of 50 to 150 ms: at most one count per tenth of a
    millisecond, however long the session runs."""
    rng = random.Random(1)
    times = FrameTimes()
    for _ in range(100_000):
        ms = rng.uniform(50.0, 150.0)
        times.add(infer_ms=ms, process_ms=ms)
    assert len(times._counts["infer"]) <= 1001
    summary = times.summary()
    assert summary is not None
    assert summary["infer"]["n"] == 100_000
    assert summary["infer"]["p50_ms"] == pytest.approx(100.0, abs=1.0)
    assert summary["infer"]["p90_ms"] == pytest.approx(140.0, abs=1.0)
