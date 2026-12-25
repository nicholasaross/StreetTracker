"""Ask Windows for the fast cores.

Windows 11 runs whatever a service started on the processor's efficiency cores,
to save power, and that includes everything Task Scheduler starts: the showcase,
the control panel and the panel's jobs. The same work then takes over twice as
long (2026-12-25, i7-12700KF: the showcase's disk check took 2.6-3.4 s, against
1.2 s once asked). Low priority isn't the cause: a process that a service
started at normal priority was slowed just the same.
"""

from __future__ import annotations

import sys

# From processthreadsapi.h.
_PROCESS_POWER_THROTTLING = 4  # the ProcessPowerThrottling information class
_POWER_THROTTLING_VERSION = 1
_EXECUTION_SPEED = 0x1


def run_at_full_speed() -> bool:
    """Tell Windows not to save power on this process.

    Returns whether Windows agreed; ``False`` on any other system, where there
    is nothing to ask. It covers this process only: a child starts without it,
    which is why every ``streettracker`` command asks for itself
    (:func:`streettracker.cli.main`).
    """
    if sys.platform != "win32":
        return False

    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    # Take control of the speed setting, and leave the slowing-down off.
    state = PowerThrottlingState(_POWER_THROTTLING_VERSION, _EXECUTION_SPEED, 0)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    return bool(
        kernel32.SetProcessInformation(
            kernel32.GetCurrentProcess(),
            _PROCESS_POWER_THROTTLING,
            ctypes.byref(state),
            ctypes.sizeof(state),
        )
    )
