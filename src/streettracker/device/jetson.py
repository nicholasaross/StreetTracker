"""What the Jetson's clocks are set to, read once when a session starts.

``jetson_clocks`` locks the clocks, but only until the next reboot. The Orin
rebooted on 2026-06-28, nothing locked them again, and nothing said so: every
session for the next six months took about 94 ms a frame instead of 62, too
slow for a camera that sends 10 frames a second.

``streettracker-clocks.service`` now locks them at every boot. This module is
the check on it. The runtime records what it finds in ``_meta.json`` and warns
in the journal when the clocks are free.
"""

from __future__ import annotations

import re
from pathlib import Path

from streettracker.common.schema import DeviceClocks

DEVFREQ_DIR = Path("/sys/class/devfreq")
# Where nvpmodel keeps the current mode, as "pmode:0000". Unlike asking
# nvpmodel itself, reading it needs no extra process.
POWER_MODE_FILE = Path("/var/lib/nvpmodel/status")


def read_clocks(
    devfreq_dir: Path = DEVFREQ_DIR, power_mode_file: Path = POWER_MODE_FILE
) -> DeviceClocks | None:
    """The clock limits now, or ``None`` where there is no Jetson GPU to ask.

    Never raises: this is a record of the session, not something it needs.
    """
    for gpu in sorted(devfreq_dir.glob("*gpu*")):
        try:
            return DeviceClocks.from_hz(
                (gpu / "min_freq").read_text(),
                (gpu / "max_freq").read_text(),
                power_mode=_power_mode(power_mode_file),
            )
        except (OSError, ValueError):
            continue
    return None


def _power_mode(path: Path) -> int | None:
    try:
        found = re.match(r"pmode:(\d+)", path.read_text())
    except OSError:
        return None
    return int(found[1]) if found else None
