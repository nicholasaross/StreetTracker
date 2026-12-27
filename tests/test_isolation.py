"""No test leaves this machine: ``tests/isolation.py`` refuses it.

What is tried here would do no harm if it got through. ``orin.invalid`` is a name, and 192.0.2.1 an
address, that nobody can have (RFC 2606 and RFC 5737).
"""

from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from streettracker.control import orin

from . import isolation

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("program", ["ssh", "scp", "sftp", "gh", "schtasks"])
def test_a_test_cannot_start_it(program: str) -> None:
    with pytest.raises(isolation.RefusedError, match=f"start {program} --version"):
        subprocess.run([program, "--version"], capture_output=True, timeout=20)
    assert isolation.take_refused() == [f"start {program} --version"]


@pytest.mark.parametrize(
    "command", ["ssh --version", ["/usr/bin/ssh", "--version"], ["SSH.EXE"], [Path("ssh")], b"ssh"]
)
def test_however_it_is_written(command: str | bytes | list[str | Path]) -> None:
    with pytest.raises(isolation.RefusedError):
        subprocess.run(command, capture_output=True, timeout=20)
    assert len(isolation.take_refused()) == 1


async def test_nor_by_way_of_asyncio() -> None:
    """The panel starts its jobs like this."""
    with pytest.raises(isolation.RefusedError, match="start ssh --version"):
        await asyncio.create_subprocess_exec("ssh", "--version")
    isolation.take_refused()


def test_the_tracker_cannot_be_restarted() -> None:
    """What the tests did three times on 2026-12-27, to the real one."""
    with pytest.raises(isolation.RefusedError, match="systemctl restart"):
        orin.restart_service("orin.invalid", "nobody", "no-key")
    isolation.take_refused()


@pytest.mark.skipif(sys.platform != "win32", reason="only the PC has the Orin's key")
def test_what_a_test_starts_finds_no_way_out_either() -> None:
    look = "import shutil; print([p for p in ('ssh', 'scp', 'sftp', 'gh') if shutil.which(p)])"
    found = subprocess.run([sys.executable, "-c", look], capture_output=True, text=True, timeout=60)
    assert found.stdout.strip() == "[]"


@pytest.mark.parametrize("host", ["orin.invalid", b"orin.invalid", "192.0.2.1"])
def test_nobody_else_can_be_reached(host: str | bytes) -> None:
    with pytest.raises(isolation.RefusedError, match=r"reach (orin\.invalid|192\.0\.2\.1)"):
        socket.create_connection((host, 9), timeout=1)
    assert len(isolation.take_refused()) == 1


@pytest.mark.parametrize("call", ["connect", "connect_ex"])
def test_nor_by_a_bare_address(call: str) -> None:
    with socket.socket() as s:
        s.settimeout(1)
        with pytest.raises(isolation.RefusedError, match=r"reach 192\.0\.2\.1"):
            getattr(s, call)(("192.0.2.1", 9))
    isolation.take_refused()


@pytest.mark.parametrize("host", ["orin.invalid", "192.0.2.1"])
async def test_nor_by_a_connection_of_asyncio(host: str) -> None:
    with pytest.raises(isolation.RefusedError, match=f"reach {host}"):
        await asyncio.wait_for(asyncio.open_connection(host, 9), timeout=1)
    isolation.take_refused()


async def test_this_machine_itself_can() -> None:
    """The sites under test are served here."""
    server = await asyncio.start_server(lambda reader, writer: writer.close(), "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        assert await reader.read() == b""
        writer.close()
        await asyncio.to_thread(lambda: socket.create_connection(("127.0.0.1", port), 5).close())
    # Only looked up: Windows would try ::1 first, and wait two seconds for it.
    assert socket.getaddrinfo("localhost", port)
    assert isolation.take_refused() == []


def test_a_test_fails_when_the_code_hides_that_it_tried(tmp_path: Path) -> None:
    """The panel's poller logs an error and goes on, so the refusal alone may go unnoticed."""
    (tmp_path / "test_hides.py").write_text(
        "import subprocess\n\n\n"
        "def test_hides():\n"
        "    try:\n"
        "        subprocess.run(['ssh', '--version'])\n"
        "    except Exception:\n"
        "        pass\n",
        encoding="utf-8",
    )
    plain = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.conftest"]
    # Without this it looks through every folder above, where other test runs come and go.
    only_here = ["--rootdir", str(tmp_path), "--confcutdir", str(tmp_path)]
    inner = subprocess.run(
        [sys.executable, *plain, *only_here, str(tmp_path / "test_hides.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert inner.returncode == 1, inner.stdout + inner.stderr
    assert "1 passed, 1 error" in inner.stdout
    assert "tried to start ssh --version" in inner.stdout
