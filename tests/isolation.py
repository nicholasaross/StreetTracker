"""Keep every test on this machine.

The code under test restarts the live tracker over ssh, publishes releases with gh, looks plates up
at the DVSA, which costs money, and replaces the PC's scheduled tasks. The tests give all of that
stand-ins. But a stand-in stands where the test expects the code to go, and a broken check sends
it elsewhere: on 2026-12-27 two checks of the control panel were broken on purpose, to see whether
its tests notice, and the panel under test restarted the real tracker.

So the ways out are shut here, for the whole run and not test by test, because a thread can outlive
its test. Two things aren't seen and still need care: the video streams that OpenCV opens, and the
connections that a program started by a test makes itself.
"""

from __future__ import annotations

import functools
import os
import socket
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

# ssh, scp and sftp reach the Orin, gh reaches GitHub.
LEAVES = ("ssh", "scp", "sftp", "gh")
# schtasks stays on this PC, but it would change what Windows starts at the next logon.
REFUSED = (*LEAVES, "schtasks")
# This machine, as clients and servers write it.
HERE = ("localhost", "::1", "", "0.0.0.0", "::")

_refused: list[str] = []


class RefusedError(Exception):
    """Not an ``OSError``: the code takes those for a device that is switched off."""


def shut() -> None:
    """Shut the ways out for the rest of the run."""
    _ask_first(subprocess.Popen, "__init__", _started)
    _ask_first(socket, "getaddrinfo", lambda host, *_, **__: _reached(host))
    _ask_first(socket.socket, "connect", _connected)
    _ask_first(socket.socket, "connect_ex", _connected)
    if sys.platform == "win32":
        from asyncio import windows_events

        # Here asyncio connects without asking the socket.
        _ask_first(windows_events.IocpProactor, "connect", _connected)
        os.environ["PATH"] = _without_ways_out(os.environ["PATH"])


def take_refused() -> list[str]:
    """What was refused since the last call."""
    taken = _refused[:]
    del _refused[: len(taken)]
    return taken


def check() -> None:
    """Fail the test that ends now if something was refused, since the code may have hidden it."""
    if tried := take_refused():
        pytest.fail(
            f"tried to {' and to '.join(tried)}. "
            "Nothing in a test may leave this machine, so give the code a stand-in: see "
            "tests/isolation.py. It can also be a thread that an earlier test left behind.",
            pytrace=False,
        )


def _ask_first(owner: Any, name: str, refuse: Callable[..., str]) -> None:
    """Put ``refuse`` before ``owner.name``. It gets the same arguments and says what the call would
    do that a test may not, or nothing."""
    real = getattr(owner, name)

    @functools.wraps(real)
    def guarded(*args: Any, **named: Any) -> Any:
        if tried := refuse(*args, **named):
            _refused.append(tried)
            raise RefusedError(f"a test tried to {tried} (tests/isolation.py)")
        return real(*args, **named)

    setattr(owner, name, guarded)


def _started(_popen: subprocess.Popen, args: Any, *_: Any, **__: Any) -> str:
    if isinstance(args, str):
        words = args.split()
    else:
        words = [args] if isinstance(args, (bytes, os.PathLike)) else args
    if not words or Path(os.fsdecode(words[0])).stem.lower() not in REFUSED:
        return ""
    return f"start {' '.join(map(str, words))}"


def _connected(*args: Any) -> str:
    """The address comes last in each of the calls. Only one of the network is a tuple."""
    return _reached(args[-1][0]) if isinstance(args[-1], tuple) else ""


def _reached(host: Any) -> str:
    name = host.decode() if isinstance(host, bytes) else host
    if not isinstance(name, str) or name in HERE or name.startswith("127."):
        return ""
    return f"reach {name}"


def _without_ways_out(path: str) -> str:
    """The PATH for what the tests start, which none of the above can ask first.

    On Windows these programs have folders of their own. Elsewhere they share one with everything
    else, and stay: only the PC has the Orin's key.
    """
    return os.pathsep.join(
        folder
        for folder in path.split(os.pathsep)
        if not any(Path(folder, f"{program}.exe").is_file() for program in LEAVES)
    )
