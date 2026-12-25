"""Reading the Jetson's clock limits for the session's metadata."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from streettracker.common.schema import DeviceClocks
from streettracker.device.jetson import read_clocks

REPO_ROOT = Path(__file__).resolve().parents[2]


def _jetson(
    root: Path, low: str, high: str, *, mode: str | None = "pmode:0000"
) -> tuple[Path, Path]:
    """The two places the clocks are read from, as the Orin lays them out."""
    devfreq = root / "devfreq"
    for name, limits in (("17000000.gpu", (low, high)), ("15480000.nvdec", ("1", "2"))):
        (devfreq / name).mkdir(parents=True)
        (devfreq / name / "min_freq").write_text(limits[0])
        (devfreq / name / "max_freq").write_text(limits[1])
    status = root / "status"
    if mode is not None:
        status.write_text(mode)
    return devfreq, status


def test_free_clocks_as_the_orin_leaves_them_after_a_reboot(tmp_path: Path) -> None:
    clocks = read_clocks(*_jetson(tmp_path, "306000000\n", "612000000\n"))
    assert clocks == DeviceClocks(306, 612, power_mode=0)
    assert not clocks.locked


def test_locked_clocks_have_equal_limits(tmp_path: Path) -> None:
    clocks = read_clocks(*_jetson(tmp_path, "918000000\n", "918000000\n", mode="pmode:0001"))
    assert clocks == DeviceClocks(918, 918, power_mode=1)
    assert clocks.locked


@pytest.mark.parametrize("mode", [None, "", "something else"])
def test_an_unreadable_power_mode_does_not_lose_the_clocks(
    tmp_path: Path, mode: str | None
) -> None:
    clocks = read_clocks(*_jetson(tmp_path, "306000000", "612000000", mode=mode))
    assert clocks == DeviceClocks(306, 612, power_mode=None)


def test_no_answer_away_from_a_jetson(tmp_path: Path) -> None:
    assert read_clocks(tmp_path / "missing", tmp_path / "missing") is None
    devfreq, status = _jetson(tmp_path, "306000000", "612000000")
    (devfreq / "17000000.gpu").rename(devfreq / "17000000.vic")  # other devices only
    assert read_clocks(devfreq, status) is None


def test_odd_or_missing_limits_are_no_answer(tmp_path: Path) -> None:
    devfreq, status = _jetson(tmp_path, "", "612000000")
    assert read_clocks(devfreq, status) is None
    (devfreq / "17000000.gpu" / "min_freq").unlink()
    assert read_clocks(devfreq, status) is None


def test_the_fix_the_warnings_name_exists() -> None:
    """The journal and the panel both tell the operator to run this."""
    path = REPO_ROOT / "scripts" / "setup_orin.sh"
    script = path.read_text(encoding="utf-8")
    assert "--clocks-only) CLOCKS_ONLY=1" in script
    assert "streettracker-clocks.service" in script
    if os.name == "posix":  # they name the script itself, so it has to be executable
        assert os.access(path, os.X_OK)
    assert (REPO_ROOT / "scripts" / "systemd" / "streettracker-clocks.service").is_file()
