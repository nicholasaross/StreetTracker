"""Tests for the Orin status probe.

The probe shells out to ``ssh``; these patch ``subprocess.run`` (the same
approach as ``tests/test_cli/test_pull.py``) to exercise the parse + the
non-fatal / timeout degradation without touching the network.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from streettracker.cli.pull import RemoteInventory
from streettracker.control import orin


def _completed(
    stdout: str = "", returncode: int = 0, stderr: str = ""
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def test_parse_session_start_valid_and_junk() -> None:
    ts = orin.parse_session_start("session_20200101_000000")
    assert ts is not None and ts > 0
    assert orin.parse_session_start("not_a_session") is None
    assert orin.parse_session_start("session_garbage") is None
    assert orin.parse_session_start(None) is None


def test_live_snapshot_active_session() -> None:
    out = "ACTIVE active\nSESSION session_20200101_000000\nVEH 4210\nPPL 1500\n"
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(out)):
        st = orin.orin_live_snapshot()
    assert st.reachable is True
    assert st.service_active == "active"
    assert st.live_session == "session_20200101_000000"
    assert st.vehicle_snaps == 4210
    assert st.person_snaps == 1500
    assert st.session_start_unix is not None
    # Active + a past start -> a positive runtime is computed client-of-the-poll.
    assert st.session_runtime_s is not None and st.session_runtime_s > 0


@pytest.mark.parametrize(
    ("line", "limits", "locked"),
    [
        ("GPU 306000000 612000000\n", (306, 612), False),  # after a reboot
        ("GPU 612000000 612000000\n", (612, 612), True),
        ("GPU \n", None, None),  # no GPU to ask
        ("GPU 306000000\n", None, None),
        ("GPU not numbers\n", None, None),
        ("", None, None),
    ],
)
def test_live_snapshot_reports_the_clocks(
    line: str, limits: tuple[int, int] | None, locked: bool | None
) -> None:
    """Free clocks slow the tracker without failing anything, so the panel
    warns. It must not warn when it can't tell."""
    out = f"ACTIVE active\n{line}SESSION session_20200101_000000\nVEH 1\nPPL 2\n"
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(out)) as run:
        st = orin.orin_live_snapshot()
    assert "/sys/class/devfreq/" in run.call_args.args[0][-1]
    d = json.loads(json.dumps(st.to_json_dict()))
    assert d["clocks_locked"] is locked
    if limits is None:
        assert d["clocks"] is None
    else:
        assert (d["clocks"]["gpu_min_mhz"], d["clocks"]["gpu_max_mhz"]) == limits
    assert st.vehicle_snaps == 1  # the rest is read either way


# What the probe prints for the device's own readings: one line each.
_READINGS = {
    "TEMPS": "55250 55093 54437 54781 54000 55062",
    "FAN": "1957",
    "POWER": "4968 1584",
    "MEM": "MemTotal: 8000000 kB MemAvailable: 5500000 kB",
    "DISK": "/dev/nvme0n1p1 981877272 80389640 851537272 9% /",
    "UP": "5475091.04 28108284.18",
}
_READING_FIELDS = {
    "TEMPS": {"temp_c": 55.25},  # the hottest of the zones
    "FAN": {"fan_rpm": 1957},
    "POWER": {"power_w": 7.869312},
    "MEM": {"mem_used_bytes": 2_500_000 * 1024, "mem_total_bytes": 8_000_000 * 1024},
    "DISK": {"disk_used_bytes": 80_389_640 * 1024, "disk_total_bytes": 981_877_272 * 1024},
    "UP": {"uptime_s": 5475091.04},
}


def _snapshot_with(readings: dict[str, str]) -> dict[str, Any]:
    lines = "".join(f"{tag} {text}\n" for tag, text in readings.items())
    out = f"ACTIVE active\n{lines}SESSION session_20200101_000000\nVEH 1\nPPL 2\n"
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(out)):
        st = orin.orin_live_snapshot()
    assert (st.service_active, st.vehicle_snaps, st.person_snaps) == ("active", 1, 2)
    d: dict[str, Any] = json.loads(json.dumps(st.to_json_dict()))
    return d


def test_live_snapshot_reports_how_the_device_is_doing() -> None:
    d = _snapshot_with(_READINGS)
    expected = {k: v for fields in _READING_FIELDS.values() for k, v in fields.items()}
    assert d["readings"] == pytest.approx(expected)
    assert d["running_hot"] is False


@pytest.mark.parametrize("tag", list(_READINGS))
@pytest.mark.parametrize("text", [None, "", "not a reading", "9% /"])
def test_a_missing_sensor_leaves_out_only_its_own_reading(tag: str, text: str | None) -> None:
    """The kernel refuses to read some sensors while their part of the chip is
    off, and a new JetPack may move one. The card then shows a dash."""
    readings = {k: v for k, v in _READINGS.items() if k != tag}
    if text is not None:
        readings[tag] = text
    d = _snapshot_with(readings)
    expected = {k: v for fields in _READING_FIELDS.values() for k, v in fields.items()}
    assert d["readings"] == pytest.approx(expected | dict.fromkeys(_READING_FIELDS[tag]))


@pytest.mark.parametrize("tag", ["POWER", "MEM", "DISK"])
def test_half_a_reading_is_no_reading(tag: str) -> None:
    """These three need two numbers. One alone would be a wrong value."""
    d = _snapshot_with({**_READINGS, tag: "4968"})
    assert {k: d["readings"][k] for k in _READING_FIELDS[tag]} == dict.fromkeys(
        _READING_FIELDS[tag]
    )


@pytest.mark.parametrize(
    ("temps", "hot"), [("55250", False), ("88999", False), ("54000 89000", True), ("", False)]
)
def test_the_card_changes_colour_before_the_device_slows_down(temps: str, hot: bool) -> None:
    assert _snapshot_with({**_READINGS, "TEMPS": temps})["running_hot"] is hot


@pytest.mark.skipif(sys.platform == "win32", reason="the probe is written for a Linux shell")
def test_the_probe_itself_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests above hand the parser what the probe should print. This one runs
    the probe, on the machine the tests are on, so a slip in its shell text shows."""
    session = tmp_path / "session_20200101_000000"
    session.mkdir()
    (session / "vehicle_1_main_1.jpg").touch()

    def run_here(_host: str, _user: str, _key: str, cmd: str, **_kw: Any) -> tuple[int, str, str]:
        done = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
        return done.returncode, done.stdout, done.stderr

    monkeypatch.setattr(orin, "_ssh", run_here)
    st = orin.orin_live_snapshot(remote_parent=str(tmp_path))
    assert st.reachable, st.error
    assert (st.live_session, st.vehicle_snaps, st.person_snaps) == (session.name, 1, 0)
    # Every Linux machine has these three. Its other sensors depend on the board.
    r = st.readings
    assert r is not None
    assert r.mem_used_bytes and r.mem_total_bytes and 0 < r.mem_used_bytes < r.mem_total_bytes
    assert r.disk_used_bytes and r.disk_total_bytes and 0 < r.disk_used_bytes < r.disk_total_bytes
    assert r.uptime_s and r.uptime_s > 0


def test_live_snapshot_inactive_has_no_runtime() -> None:
    out = "ACTIVE inactive\nSESSION session_20200101_000000\nVEH 0\nPPL 0\n"
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(out)):
        st = orin.orin_live_snapshot()
    assert st.reachable is True
    assert st.service_active == "inactive"
    # Runtime is only meaningful while recording -> suppressed when not active.
    assert st.session_runtime_s is None


def test_live_snapshot_unreachable_is_non_fatal() -> None:
    with patch(
        "streettracker.control.orin.subprocess.run",
        return_value=_completed(
            returncode=255, stderr="ssh: connect to host orin port 22: timed out"
        ),
    ):
        st = orin.orin_live_snapshot()
    assert st.reachable is False
    assert st.error and "timed out" in st.error
    assert st.live_session is None


def test_live_snapshot_timeout_is_non_fatal() -> None:
    def _raise(*_a: Any, **_k: Any) -> None:
        raise subprocess.TimeoutExpired(cmd="ssh", timeout=20)

    with patch("streettracker.control.orin.subprocess.run", side_effect=_raise):
        st = orin.orin_live_snapshot()
    assert st.reachable is False
    assert st.error and "timed out" in st.error


def test_live_snapshot_missing_ssh_binary() -> None:
    with patch("streettracker.control.orin.subprocess.run", side_effect=OSError("no ssh")):
        st = orin.orin_live_snapshot()
    assert st.reachable is False
    assert st.error and "ssh" in st.error


def test_pull_preview_delegates_to_remote_inventory() -> None:
    inv = RemoteInventory(bytes=1_000_000, files=10, main_snaps=8)
    with patch("streettracker.control.orin.remote_inventory", return_value=inv) as m:
        got = orin.pull_preview("session_x", "orin", "u", "/k", "/srv/output")
    assert got.bytes == 1_000_000
    # remote path is parent + session.
    assert m.call_args.args[-1] == "/srv/output/session_x"


def test_estimate_transfer_seconds() -> None:
    # 50 MB at 25 MB/s ~ 2 s.
    assert abs(orin.estimate_transfer_seconds(50 * 1024 * 1024, 25.0) - 2.0) < 0.01
    assert orin.estimate_transfer_seconds(123, 0) == 0.0


# ----------------------------------------------------------------------
# Remote session enumeration.
#
# The panel used to surface only `live_session`, so a CLOSED session that
# was never pulled was invisible on the dashboard. Two sat unpulled for
# days while everything the panel did show got enriched -- one of them
# inside the device's ~7-day snap-prune window (2026-07-20).

_SESS_OUT = (
    "ACTIVE active\n"
    "SESSION session_20200105_120000\n"
    "VEH 10\nPPL 5\n"
    "SESS session_20200105_120000 open 15\n"
    "SESS session_20200104_090000 closed 646\n"
    "SESS session_20200101_000000 closed 0\n"
)


def test_snapshot_lists_sessions_on_the_device() -> None:
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(_SESS_OUT)):
        st = orin.orin_live_snapshot()
    assert [s.name for s in st.sessions] == [
        "session_20200105_120000",
        "session_20200104_090000",
        "session_20200101_000000",
    ]
    assert [s.main_snaps for s in st.sessions] == [15, 646, 0]
    assert [s.closed for s in st.sessions] == [False, True, True]


def test_only_the_newest_session_is_live_and_only_while_active() -> None:
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(_SESS_OUT)):
        st = orin.orin_live_snapshot()
    assert [s.is_live for s in st.sessions] == [True, False, False]

    # A stale dir left by a crashed service is not "live".
    stopped = _SESS_OUT.replace("ACTIVE active", "ACTIVE inactive")
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(stopped)):
        st = orin.orin_live_snapshot()
    assert all(not s.is_live for s in st.sessions)


def test_prune_countdown_tracks_session_age() -> None:
    """Days-left is what makes an unpulled session urgent; a session older
    than the window reports negative, i.e. its snaps are already going."""
    fresh = orin.RemoteSession(name="s", start_unix=time.time() - 86400)
    assert fresh.prune_days_left is not None
    assert 5.9 < fresh.prune_days_left < 6.1

    old = orin.RemoteSession(name="s", start_unix=time.time() - 10 * 86400)
    assert old.prune_days_left is not None and old.prune_days_left < 0

    assert orin.RemoteSession(name="s").prune_days_left is None


def test_probe_is_bounded_to_recent_sessions() -> None:
    """The probe runs every ~45s and costs a `find` per dir; the device
    holds ~60 session dirs, so it must not walk all of them."""
    assert "head -{recent}" in orin._PROBE
    captured: dict[str, Any] = {}

    def _capture(args: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = args[-1]
        return _completed(_SESS_OUT)

    with patch("streettracker.control.orin.subprocess.run", side_effect=_capture):
        orin.orin_live_snapshot()
    assert f"head -{orin.RECENT_SESSIONS}" in captured["cmd"]


def test_sessions_survive_json_serialisation() -> None:
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(_SESS_OUT)):
        st = orin.orin_live_snapshot()
    d = st.to_json_dict()
    assert d["sessions"][1]["name"] == "session_20200104_090000"
    assert d["sessions"][1]["main_snaps"] == 646
    assert "prune_days_left" in d["sessions"][1]


def test_snapshot_without_session_lines_still_parses() -> None:
    """Older device / probe mismatch must not break the poller."""
    out = "ACTIVE active\nSESSION session_20200101_000000\nVEH 1\nPPL 2\n"
    with patch("streettracker.control.orin.subprocess.run", return_value=_completed(out)):
        st = orin.orin_live_snapshot()
    assert st.sessions == []
    assert st.vehicle_snaps == 1
