"""The speed calibration: metres per pixel, from the command line or
``configs/showcase.json``. The people step and the showcase share it, or the
same walk would be a jog on one page and a stroll on the other."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from streettracker.analysis.calibration import resolve_m_per_px


@pytest.mark.parametrize(
    ("m_per_px", "road_length_m", "config", "expected"),
    [
        # The most direct setting wins, and the command line over the file.
        (0.05, 80.1, {"m_per_px": 0.9}, 0.05),
        (None, 80.1, {"m_per_px": 0.9}, 0.1),
        (None, None, {"m_per_px": 0.9, "road_length_m": 80.1}, 0.9),
        (None, None, {"m_per_px": None, "road_length_m": 80.1}, 0.1),
        (None, None, {"m_per_px": "0.9"}, 0.9),
        (0.0, None, {"m_per_px": 0.9}, 0.0),  # given, however odd
        (None, None, {"_comment": "nothing set"}, None),
    ],
)
def test_where_the_calibration_comes_from(
    tmp_path: Path,
    m_per_px: float | None,
    road_length_m: float | None,
    config: dict[str, Any],
    expected: float | None,
) -> None:
    path = tmp_path / "showcase.json"
    path.write_text(json.dumps(config))
    got = resolve_m_per_px(m_per_px, road_length_m, config_path=path)
    assert got == (None if expected is None else pytest.approx(expected))


@pytest.mark.parametrize("left", [None, b"", b'{"m_per_', b"\x00" * 64, b"[0.9]"])
def test_a_damaged_config_is_no_calibration(tmp_path: Path, left: bytes | None) -> None:
    path = tmp_path / "showcase.json"
    if left is not None:
        path.write_bytes(left)
    assert resolve_m_per_px(None, None, config_path=path) is None
