"""``streettracker autostart``: have Windows start the two sites at logon.

    streettracker autostart           # create the two scheduled tasks, or bring them up to date
    streettracker autostart --check   # say what differs, and change nothing

The showcase and the control panel run on the PC as two scheduled tasks. This is
their definition. Until 2026-12-27 it was only in the PC's Task Scheduler, so to
change a task, change it here and run the command again. What a task starts is
:mod:`streettracker.control.run_site`.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape

from streettracker.control.run_site import REPO

# The scheduled task of each site, by the command that serves it.
TASKS = {"showcase": "StreetTrackerShowcase", "control": "StreetTrackerControlPanel"}

_NAMESPACE = "http://schemas.microsoft.com/windows/2004/02/mit/task"

# Left to itself, Windows would stop a task after three days, and wouldn't start it
# while the PC runs on a battery, which a UPS can look like. The last setting is the
# scheduler's current engine, which its own tools choose too.
_TASK = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.3" xmlns="{namespace}">
  <RegistrationInfo>
    <Description>{description}</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <UserId>{user}</UserId>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{user}</UserId>
      <LogonType>InteractiveToken</LogonType>
    </Principal>
  </Principals>
  <Settings>
    <Enabled>true</Enabled>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>3</Count>
    </RestartOnFailure>
    <UseUnifiedSchedulingEngine>true</UseUnifiedSchedulingEngine>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{command}</Command>
      <Arguments>-m streettracker.control.run_site {site}</Arguments>
      <WorkingDirectory>{root}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def _pythonw(root: Path) -> Path:
    return root / ".venv" / "Scripts" / "pythonw.exe"


def task_xml(site: str, root: Path, user: str) -> str:
    """The task that serves ``site`` from the checkout at ``root``."""
    values = {
        "namespace": _NAMESPACE,
        "description": f"Runs: streettracker {site}. Made by: streettracker autostart",
        "user": user,
        "command": str(_pythonw(root)),
        "site": site,
        "root": str(root),
    }
    return _TASK.format(**{name: escape(value) for name, value in values.items()})


def _values(xml: str) -> dict[str, str]:
    """Every value in a task's XML by its place, such as ``Settings/ExecutionTimeLimit``."""
    found: dict[str, str] = {}

    def walk(node: ElementTree.Element, place: str) -> None:
        if len(node) == 0:
            found[place] = (node.text or "").strip()
        for child in node:
            walk(child, f"{place}/{child.tag.rpartition('}')[2]}".lstrip("/"))

    # The first line names an encoding, which text no longer has.
    walk(ElementTree.fromstring(re.sub(r"^\s*<\?xml.*?\?>", "", xml)), "")
    return found


def differences(wanted: str, registered: str) -> list[str]:
    """How a registered task differs from the one it should be, a line each.

    The user is left out: Windows may answer with a number for the name it was given.
    """
    # A task without this one is enabled.
    have = {"Settings/Enabled": "true", **_values(registered)}
    return [
        f"{place}: {have.get(place, 'missing')}, should be {value}"
        for place, value in _values(wanted).items()
        if not place.endswith("UserId") and have.get(place) != value
    ]


def _schtasks(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["schtasks", *args], capture_output=True, text=True, errors="replace")


def registered_xml(name: str) -> str | None:
    """The task as Windows has it, or ``None`` when there is none of that name."""
    answer = _schtasks("/Query", "/TN", name, "/XML")
    return answer.stdout if answer.returncode == 0 else None


def register(name: str, xml: str) -> str:
    """Create the task, or replace it. Returns what Windows had against it, or ``""``."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "task.xml"
        file.write_text(xml, encoding="utf-16")
        answer = _schtasks("/Create", "/TN", name, "/XML", str(file), "/F")
    if answer.returncode == 0:
        return ""
    return (answer.stderr or answer.stdout).strip() or f"schtasks ended with {answer.returncode}"


def _on_windows() -> bool:
    return sys.platform == "win32"


def _why_not_here(root: Path) -> str | None:
    """Why the tasks can't be made for this checkout, if so."""
    if not _on_windows():
        return "this is for the Windows PC. The Orin runs scripts/systemd/streettracker.service"
    if (root / ".git").is_file():
        return f"{root} is a linked worktree, which won't stay. Run this from the main checkout"
    if not _pythonw(root).exists():
        return f"{_pythonw(root)} is missing. First run: uv sync --extra alpr --extra dev"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="streettracker autostart",
        description="Have Windows start the showcase and the control panel at logon: "
        "create their two scheduled tasks, or bring them up to date.",
    )
    parser.add_argument("--check", action="store_true", help="say what differs, and change nothing")
    args = parser.parse_args(argv)

    problem = _why_not_here(REPO)
    if problem is not None:
        print(f"[autostart] {problem}.", file=sys.stderr)
        return 2

    user = f"{os.environ['USERDOMAIN']}\\{os.environ['USERNAME']}"
    result, changed = 0, False
    for site, name in TASKS.items():
        wanted, registered = task_xml(site, REPO, user), registered_xml(name)
        found = differences(wanted, registered) if registered else ["there is no such task"]
        if not found:
            print(f"[autostart] {name}: as it should be")
            continue
        if args.check:
            print(f"[autostart] {name}:", *found, sep="\n    ")
            result = 1
            continue
        refused = register(name, wanted)
        if refused:
            print(f"[autostart] {name}: Windows refused. {refused}", file=sys.stderr)
            result = 1
            continue
        print(f"[autostart] {name}: {'updated' if registered else 'created'}")
        changed = True
    if changed:
        print(
            "[autostart] This counts from the next start on. To restart a site now, in PowerShell:"
        )
        print("    Stop-ScheduledTask <name>; Start-ScheduledTask <name>")
        print("    Stopping the control panel ends its running jobs.")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
