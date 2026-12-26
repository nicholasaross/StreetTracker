"""The speed calibration: metres per pixel, from the command line or
``configs/showcase.json``. The people step and the showcase must agree on it,
or the same walk is a jog on one page and a stroll on the other."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from streettracker.analysis.people import resolve_m_per_px
from streettracker.web.server import load_m_per_px

both = pytest.mark.parametrize("resolve", [resolve_m_per_px, load_m_per_px])


@both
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
    resolve: Any,
    m_per_px: float | None,
    road_length_m: float | None,
    config: dict[str, Any],
    expected: float | None,
) -> None:
    path = tmp_path / "showcase.json"
    path.write_text(json.dumps(config))
    got = resolve(m_per_px, road_length_m, config_path=path)
    assert got == (None if expected is None else pytest.approx(expected))


@both
@pytest.mark.parametrize("left", [None, b"", b'{"m_per_', b"\x00" * 64])
def test_a_damaged_config_is_no_calibration(
    tmp_path: Path, resolve: Any, left: bytes | None
) -> None:
    path = tmp_path / "showcase.json"
    if left is not None:
        path.write_bytes(left)
    assert resolve(None, None, config_path=path) is None
