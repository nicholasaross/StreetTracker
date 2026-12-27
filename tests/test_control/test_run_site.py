"""What the scheduled tasks start (``control/run_site.py``)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from streettracker.control import run_site

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")


def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _wait_for(condition: Callable[[], bool], timeout: float = 20.0) -> bool:
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


@pytest.fixture
def log(tmp_path: Path) -> Path:
    return tmp_path / "site_detached.log"


def test_the_log_holds_what_the_site_says_and_its_exit_code_is_passed_on(
    log: Path, tmp_path: Path
) -> None:
    code = "import os, sys; print(os.getcwd()); print('went wrong', file=sys.stderr); sys.exit(3)"
    assert run_site.run(_python(code), log, tmp_path) == 3
    folder, error = log.read_text().splitlines()
    assert Path(folder).samefile(tmp_path)
    assert error == "went wrong"


def test_the_log_can_be_read_while_the_site_runs(
    log: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    end = tmp_path / "end"
    code = (
        "import pathlib, time\n"
        "print('serving')\n"
        f"while not pathlib.Path({str(end)!r}).exists(): time.sleep(0.02)\n"
    )
    with ThreadPoolExecutor() as pool:
        exit_code = pool.submit(run_site.run, _python(code), log, tmp_path)
        try:
            assert _wait_for(lambda: log.exists() and log.read_text() == "serving\n", timeout=10)
            assert not exit_code.done()
        finally:
            end.touch()
        assert exit_code.result(timeout=20) == 0


def test_the_log_of_the_run_before_is_kept(log: Path, tmp_path: Path) -> None:
    for run in ("first", "second", "third"):
        run_site.run(_python(f"print({run!r})"), log, tmp_path)
    assert log.read_text() == "third\n"
    assert (tmp_path / "site_detached.previous.log").read_text() == "second\n"


def test_a_site_that_cannot_be_started_says_so_in_the_log(log: Path, tmp_path: Path) -> None:
    assert run_site.run(["no-such-program"], log, tmp_path) == 1
    assert log.read_text().startswith("could not start no-such-program: ")


@pytest.mark.parametrize("site", ["showcase", "control"])
def test_a_task_runs_the_site_from_this_checkout(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[object] = []

    def run(command: list[str], log: Path, cwd: Path) -> int:
        calls.append((" ".join(command), log.relative_to(cwd).as_posix(), cwd))
        return 7

    # What is started before the tie would outlive the task.
    monkeypatch.setattr(run_site, "tie_children_to_this_process", lambda: calls.append("tied"))
    monkeypatch.setattr(run_site, "run", run)
    assert run_site.main([site]) == 7
    assert calls == [
        "tied",
        (
            f"uv run --no-sync streettracker {site} --output-root output",
            f".claude/{site}_detached.log",
            Path(__file__).resolve().parents[2],
        ),
    ]


# ----------------------------------------------------------------------
# What only Windows does.


def _launcher(log: Path, code: str, *, before: str = "") -> str:
    """The code of a launcher that runs ``code`` as its site."""
    return (
        "from pathlib import Path\n"
        "from streettracker.control import run_site\n"
        f"{before}\n"
        f"run_site.run({_python(code)!r}, Path({str(log)!r}), Path({str(log.parent)!r}))\n"
    )


def _is_running(pid: str) -> bool:
    found = subprocess.run(
        ["tasklist", "/NH", "/FI", f"PID eq {pid}"], capture_output=True, text=True, check=True
    )
    return pid in found.stdout.split()


@windows_only
@pytest.mark.parametrize(
    "python",
    [sys.executable, getattr(sys, "_base_executable", sys.executable)],
    ids=["venv", "plain"],
)
def test_ending_the_launcher_ends_the_site_and_what_the_site_started(
    python: str, log: Path
) -> None:
    """Task Scheduler ends the one process that it started, and leaves the rest to us.

    A task starts the Python of the venv, a small program that runs the real one and takes it
    along when it ends. A plain Python has no such help, so it shows what the tie itself does.
    """
    site = (
        "import os, subprocess, sys, time\n"
        "job = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(os.getpid(), job.pid, 'end')\n"
        "time.sleep(60)\n"
    )
    tie = "assert run_site.tie_children_to_this_process()"
    launcher = subprocess.Popen(
        [python, "-c", _launcher(log, site, before=tie)],
        env={**os.environ, "PYTHONPATH": str(Path(run_site.__file__).parents[2])},
    )
    assert _wait_for(lambda: log.exists() and log.read_text().endswith("end\n"))
    pids = log.read_text().split()[:-1]
    assert [_is_running(pid) for pid in pids] == [True, True]

    launcher.kill()
    assert _wait_for(lambda: not any(_is_running(pid) for pid in pids), timeout=10)
    launcher.wait(timeout=10)


@windows_only
def test_no_window_opens(log: Path) -> None:
    # A task gives its program no console, and pythonw doesn't make one. Pytest may
    # have one, and what it starts would share that.
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    site = "import ctypes; print(ctypes.windll.kernel32.GetConsoleWindow())"
    subprocess.run([pythonw, "-c", _launcher(log, site)], check=True, timeout=60)
    assert log.read_text() == "0\n"
