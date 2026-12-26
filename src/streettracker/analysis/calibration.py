"""How many metres a pixel of the tracker's picture stands for.

One number for the whole road: its real length over its length in the picture.
The showcase shows mph with it, and the people step tells walkers from joggers.
It ignores perspective, so the speeds are approximate.
"""

from __future__ import annotations

from pathlib import Path

from streettracker.common.fileio import read_json

#: The traced road's length along its axis of travel, in pixels of the 896x512
#: picture the tracker works on. Measured on the polygon in
#: ``.claude/triggers_proposal.json``: measure it again if that polygon or the
#: size of the picture changes.
DEFAULT_ROAD_AXIS_PX = 801.0


def resolve_m_per_px(
    m_per_px: float | None,
    road_length_m: float | None,
    *,
    config_path: Path = Path("configs/showcase.json"),
) -> float | None:
    """Metres per pixel, or ``None`` when nothing sets it (speeds then stay in
    pixels per second).

    A command's ``--m-per-px`` comes first, then its ``--road-length-m``, then
    ``m_per_px`` or ``road_length_m`` in ``config_path``."""
    if m_per_px is not None:
        return m_per_px
    if road_length_m is not None:
        return road_length_m / DEFAULT_ROAD_AXIS_PX
    config = read_json(config_path)
    if isinstance(config, dict):
        if config.get("m_per_px") is not None:
            return float(config["m_per_px"])
        if config.get("road_length_m") is not None:
            return float(config["road_length_m"]) / DEFAULT_ROAD_AXIS_PX
    return None
