"""common/full_speed.py: keeping our work off the efficiency cores."""

from __future__ import annotations

import subprocess
import sys

import pytest

from streettracker.common.full_speed import run_at_full_speed

# Prints the process's power mark before and after asking. In a fresh process,
# so the test run itself isn't changed.
_READ_BACK = """
import ctypes
from ctypes import wintypes
from streettracker.common.full_speed import run_at_full_speed

kernel32 = ctypes.WinDLL("kernel32")
kernel32.GetCurrentProcess.restype = wintypes.HANDLE
kernel32.GetProcessInformation.argtypes = [
    wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
]

def mark():
    state = (wintypes.ULONG * 3)(1, 0, 0)  # version, control mask, state mask
    assert kernel32.GetProcessInformation(kernel32.GetCurrentProcess(), 4, state, 12)
    return tuple(state)

print(mark(), run_at_full_speed(), mark())
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_windows_is_told_not_to_slow_this_process() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _READ_BACK], capture_output=True, text=True, check=True, timeout=60
    )
    # Before: the system decides. After: we control the speed, slowing is off.
    assert result.stdout.strip() == "(1, 0, 0) True (1, 1, 0)"


def test_other_systems_have_nothing_to_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert run_at_full_speed() is False
