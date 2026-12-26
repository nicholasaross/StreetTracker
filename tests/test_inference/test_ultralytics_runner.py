"""UltralyticsTracker — result conversion, and the tracker's settings.

We don't load a real model here (ultralytics + torch are 2GB of wheels);
instead we test ``_ultralytics_results_to_detections`` against a stub that
quacks like an ``ultralytics.engine.results.Results`` object, and which
settings file the tracker is given. That covers the only
StreetTracker-specific logic in the runner — Ultralytics itself
is exercised in phase-3 end-to-end tests on the Orin.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from streettracker.inference.ultralytics_runner import (
    TRACKER_CONFIG,
    UltralyticsTracker,
    _ultralytics_results_to_detections,
)


@dataclass
class _FakeTensor:
    """Minimal stand-in for a torch.Tensor that supports .cpu().tolist()."""

    data: list

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> list:
        return self.data


@dataclass
class _FakeBoxes:
    xyxy: _FakeTensor
    conf: _FakeTensor
    cls: _FakeTensor
    id: _FakeTensor | None

    def __len__(self) -> int:
        return len(self.xyxy.data)


@dataclass
class _FakeResults:
    boxes: _FakeBoxes | None


def _make_results(xyxy, conf, cls, ids=None) -> _FakeResults:
    boxes = _FakeBoxes(
        xyxy=_FakeTensor(xyxy),
        conf=_FakeTensor(conf),
        cls=_FakeTensor(cls),
        id=_FakeTensor(ids) if ids is not None else None,
    )
    return _FakeResults(boxes=boxes)


def test_empty_results_yields_empty_list() -> None:
    out = _ultralytics_results_to_detections(_FakeResults(boxes=None))
    assert out == []


def test_empty_boxes_yields_empty_list() -> None:
    out = _ultralytics_results_to_detections(_make_results(xyxy=[], conf=[], cls=[], ids=[]))
    assert out == []


def test_single_detection_with_track_id() -> None:
    out = _ultralytics_results_to_detections(
        _make_results(
            xyxy=[[10.0, 20.0, 110.0, 220.0]],
            conf=[0.87],
            cls=[2.0],  # car
            ids=[42.0],
        )
    )
    assert len(out) == 1
    d = out[0]
    assert d.x1 == 10.0 and d.y1 == 20.0 and d.x2 == 110.0 and d.y2 == 220.0
    assert d.score == 0.87
    assert d.class_id == 2
    assert d.track_id == 42


def test_detection_without_track_id() -> None:
    out = _ultralytics_results_to_detections(
        _make_results(
            xyxy=[[0.0, 0.0, 10.0, 10.0]],
            conf=[0.4],
            cls=[7.0],
            ids=None,
        )
    )
    assert len(out) == 1
    assert out[0].track_id is None
    assert out[0].class_id == 7


def test_multiple_detections_are_ordered() -> None:
    out = _ultralytics_results_to_detections(
        _make_results(
            xyxy=[[0.0, 0.0, 10.0, 10.0], [50.0, 60.0, 100.0, 200.0]],
            conf=[0.9, 0.5],
            cls=[2.0, 5.0],
            ids=[1.0, 2.0],
        )
    )
    assert [d.track_id for d in out] == [1, 2]
    assert [d.class_id for d in out] == [2, 5]


# ----------------------------------------------------------------------
# The tracker's settings.


def _settings(path: Path) -> dict[str, str]:
    """The ``key: value`` lines of a flat YAML file; CI has no YAML package.

    As strict as YAML where a slip is easy: a space after the colon, and no
    indentation.
    """
    lines = (line.split("#")[0] for line in path.read_text(encoding="utf-8").splitlines())
    pairs = (line.partition(": ") for line in lines if line.strip())
    return {key: value.strip().lower() for key, _, value in pairs}


def test_the_tracker_is_given_our_settings_by_full_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bare ``botsort.yaml`` would mean the file inside the Ultralytics package."""
    calls: list[dict[str, Any]] = []

    class _Yolo:
        def __init__(self, _weights: str) -> None: ...

        def track(self, **kwargs: Any) -> list[Any]:
            calls.append(kwargs)
            return []

    ultralytics = types.ModuleType("ultralytics")
    ultralytics.YOLO = _Yolo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)

    UltralyticsTracker("yolov8m.engine").track(np.zeros((8, 8, 3), dtype=np.uint8))

    [call] = calls
    assert call["tracker"] == str(TRACKER_CONFIG)
    assert TRACKER_CONFIG.is_absolute()
    assert TRACKER_CONFIG.is_file()


def test_the_settings_are_the_ones_the_tracker_was_tried_with() -> None:
    """A slip in this file would stop the live tracker at its first frame, and
    nothing else in CI reads it. Try a change on recorded video first."""
    assert _settings(TRACKER_CONFIG) == {
        "tracker_type": "botsort",
        "track_high_thresh": "0.25",
        "track_low_thresh": "0.1",
        "new_track_thresh": "0.25",
        "track_buffer": "30",
        "match_thresh": "0.8",
        "fuse_score": "true",
        "gmc_method": "none",
        "with_reid": "false",
        "model": "auto",
        "proximity_thresh": "0.5",
        "appearance_thresh": "0.8",
    }


def test_only_motion_compensation_differs_from_the_package() -> None:
    """Fails when an upgrade of Ultralytics changes its settings or adds one,
    which the tracker would then miss here. Decide whether to follow it."""
    spec = importlib.util.find_spec("ultralytics")  # finds it without the slow import
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("ultralytics is not installed")
    package = Path(next(iter(spec.submodule_search_locations)))
    theirs = _settings(package / "cfg" / "trackers" / "botsort.yaml")
    ours = _settings(TRACKER_CONFIG)

    assert (theirs.pop("gmc_method"), ours.pop("gmc_method")) == ("sparseoptflow", "none")
    assert ours == theirs
