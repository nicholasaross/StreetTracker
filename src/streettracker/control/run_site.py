"""What the two scheduled tasks start: one of the sites, without a window.

    pythonw -m streettracker.control.run_site showcase

Windows opens a window for a console program that Task Scheduler starts, or that
a program without a console starts. So the task starts this with ``pythonw``,
which has no console, and this starts the site with a console that has no window.
What the site starts in turn, such as the panel's jobs, shares that console.

This stays until the site ends, so the task counts as running for as long as the
site is up, and then passes on the site's exit code. What the site prints goes to
``.claude/<site>_detached.log``. It only waits, so it doesn't ask for the fast cores
(:mod:`streettracker.common.full_speed`). The site asks for itself.

**Stopping the task stops the site.** Task Scheduler ends only the process that it
started itself. Until 2026-12-27 the site then ran on, and kept its port. So this
puts itself in a Windows job object first. Everything started from here on belongs
to it too, and Windows ends it all together with this process.

``streettracker autostart`` makes the tasks (:mod:`streettracker.control.autostart`).
Before that they started two VBScript files, which Windows 11 will no longer run
by default from its 2027 feature update on.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]

# From winnt.h.
_EXTENDED_LIMITS = 9  # the JobObjectExtendedLimitInformation information class
_KILL_ON_JOB_CLOSE = 0x2000


def tie_children_to_this_process() -> bool:
    """Have Windows end everything started from here on when this process ends.

    Returns whether Windows agreed; ``False`` on any other system.
    """
    if sys.platform != "win32":
        return False

    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    # Nothing here closes the job. Windows does, when this process is gone, and
    # that is what ends the others.
    job = kernel32.CreateJobObjectW(None, None)
    return bool(
        job
        and kernel32.SetInformationJobObject(
            job, _EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
        )
        and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())
    )


def run(command: Sequence[str], log: Path, cwd: Path) -> int:
    """Run ``command`` to its end, with no window and its output in ``log``.

    Returns its exit code, or 1 when it could not be started. The log of the run
    before is kept beside it, so that a restart doesn't wipe what a crash printed.
    """
    with contextlib.suppress(OSError):
        os.replace(log, log.with_suffix(".previous.log"))
    with log.open("w", encoding="utf-8") as out:
        try:
            return subprocess.call(
                command,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                # Or Python holds back what it prints to a file.
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:  # pythonw has nowhere else to say so
            print(f"could not start {command[0]}: {exc}", file=out)
            return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_site", description="Serve a site with no window.")
    parser.add_argument("site", choices=["showcase", "control"])
    site = parser.parse_args(argv).site
    tie_children_to_this_process()
    # --no-sync: a sync would replace files that the other site holds open.
    command = ["uv", "run", "--no-sync", "streettracker", site, "--output-root", "output"]
    return run(command, REPO / ".claude" / f"{site}_detached.log", REPO)


if __name__ == "__main__":
    raise SystemExit(main())
