"""The two scheduled tasks (``streettracker autostart``). Windows itself is never asked."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path

import pytest

from streettracker.control import autostart, run_site

ROOT = Path("D:/Projects/R&D <new>")  # characters that mean something in XML
USER = "PC\\someone"


def _as_windows_has_it(xml: str) -> str:
    """The definition as Windows gives it back: with the user as a number and values of its own,
    and without the one that says that the task is enabled."""
    enabled = "    <Enabled>true</Enabled>\n"
    assert enabled in xml and USER in xml
    return (
        xml.replace(USER, "S-1-5-21-1-2-3-1001")
        .replace(enabled, "    <Priority>7</Priority>\n")
        .replace("  </RegistrationInfo>", "    <URI>\\Task</URI>\n  </RegistrationInfo>")
    )


# ----------------------------------------------------------------------
# The definition.


@pytest.mark.parametrize("site", autostart.TASKS)
def test_a_task_starts_its_site_from_the_checkout(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = autostart._values(autostart.task_xml(site, ROOT, USER))
    assert values["Actions/Exec/WorkingDirectory"] == str(ROOT)
    assert values["Actions/Exec/Command"] == str(ROOT / ".venv" / "Scripts" / "pythonw.exe")
    assert values["Triggers/LogonTrigger/UserId"] == USER

    # The arguments name a module that is there, and that takes this site.
    started: list[str] = []
    monkeypatch.setattr(run_site, "tie_children_to_this_process", lambda: True)
    monkeypatch.setattr(run_site, "run", lambda command, log, cwd: started.append(command[4]) or 0)
    flag, module, *arguments = values["Actions/Exec/Arguments"].split()
    assert flag == "-m"
    assert importlib.import_module(module).main(arguments) == 0
    assert started == [site]


def test_windows_neither_stops_a_site_nor_holds_it_back() -> None:
    values = autostart._values(autostart.task_xml("showcase", ROOT, USER))
    assert values["Settings/ExecutionTimeLimit"] == "PT0S"  # or it is stopped after three days
    assert values["Settings/DisallowStartIfOnBatteries"] == "false"
    assert values["Settings/StopIfGoingOnBatteries"] == "false"


# ----------------------------------------------------------------------
# Comparing it with what Windows has.


def test_a_task_made_from_the_definition_does_not_differ() -> None:
    wanted = autostart.task_xml("control", ROOT, USER)
    assert autostart.differences(wanted, wanted) == []
    assert autostart.differences(wanted, _as_windows_has_it(wanted)) == []


@pytest.mark.parametrize(
    ("change", "difference"),
    [
        (
            (">PT0S<", ">P3D<"),
            "Settings/ExecutionTimeLimit: P3D, should be PT0S",
        ),
        (
            ("      <WorkingDirectory>D:", "      <Folder>D:"),
            f"Actions/Exec/WorkingDirectory: missing, should be {ROOT}",
        ),
        (
            ("<Priority>7</Priority>", "<Enabled>false</Enabled>"),
            "Settings/Enabled: false, should be true",
        ),
    ],
    ids=["changed", "missing", "disabled"],
)
def test_a_task_that_differs(change: tuple[str, str], difference: str) -> None:
    wanted = autostart.task_xml("control", ROOT, USER)
    registered = _as_windows_has_it(wanted)
    assert change[0] in registered
    registered = registered.replace(*change)
    if "Folder" in change[1]:
        registered = registered.replace("</WorkingDirectory>", "</Folder>")
    assert autostart.differences(wanted, registered) == [difference]


# ----------------------------------------------------------------------
# Asking Windows.


def _schtasks_answers(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stdout: str = "", stderr: str = ""
) -> list[tuple[str, ...]]:
    asked: list[tuple[str, ...]] = []

    def schtasks(*args: str) -> subprocess.CompletedProcess[str]:
        file = args[args.index("/XML") + 1] if "/Create" in args else None
        read = Path(file).read_text(encoding="utf-16") if file else ""
        asked.append((*(arg for arg in args if arg != file), read))
        return subprocess.CompletedProcess(args, returncode, stdout, stderr)

    monkeypatch.setattr(autostart, "_schtasks", schtasks)
    return asked


def test_a_task_that_is_not_there(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _schtasks_answers(monkeypatch, 1, stderr="ERROR: The system cannot find the file")
    assert autostart.registered_xml("Task") is None
    assert asked == [("/Query", "/TN", "Task", "/XML", "")]


def test_registering_replaces_the_task_there_is(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _schtasks_answers(monkeypatch, 0, stdout="SUCCESS")
    xml = autostart.task_xml("control", ROOT, USER)
    assert autostart.register("Task", xml) == ""
    assert asked == [("/Create", "/TN", "Task", "/XML", "/F", xml)]


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ({"stderr": "ERROR: Access is denied.\n"}, "ERROR: Access is denied."),
        ({}, "schtasks ended with 5"),
    ],
    ids=["with a reason", "without one"],
)
def test_windows_refuses(
    answer: dict[str, str], reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _schtasks_answers(monkeypatch, 5, **answer)
    assert autostart.register("Task", "<Task/>") == reason


# ----------------------------------------------------------------------
# The command.


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The tasks of a PC on which the command may run: their XML by name."""
    tasks: dict[str, str] = {}

    def register(name: str, xml: str) -> str:
        tasks[name] = _as_windows_has_it(xml)
        return ""

    monkeypatch.setenv("USERDOMAIN", "PC")
    monkeypatch.setenv("USERNAME", "someone")
    monkeypatch.setattr(autostart, "_why_not_here", lambda root: None)
    monkeypatch.setattr(autostart, "registered_xml", tasks.get)
    monkeypatch.setattr(autostart, "register", register)
    return tasks


def test_creates_both_tasks_once(
    windows: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert autostart.main([]) == 0
    assert list(windows) == ["StreetTrackerShowcase", "StreetTrackerControlPanel"]
    said = capsys.readouterr().out
    assert "StreetTrackerShowcase: created" in said and "ends its running jobs" in said

    before = dict(windows)
    assert autostart.main([]) == 0
    assert autostart.main(["--check"]) == 0
    assert windows == before
    said = capsys.readouterr().out.splitlines()
    assert said == [f"[autostart] {name}: as it should be" for name in before] * 2


def test_brings_a_task_up_to_date(
    windows: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    autostart.main([])
    good = dict(windows)
    windows["StreetTrackerShowcase"] = good["StreetTrackerShowcase"].replace("PT0S", "P3D")
    capsys.readouterr()

    assert autostart.main([]) == 0
    assert windows == good
    said = capsys.readouterr().out
    assert "StreetTrackerShowcase: updated" in said
    assert "StreetTrackerControlPanel: as it should be" in said


def test_check_changes_nothing(windows: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    assert autostart.main(["--check"]) == 1
    assert windows == {}
    assert capsys.readouterr().out.count("there is no such task") == 2

    autostart.main([])
    windows["StreetTrackerControlPanel"] = windows["StreetTrackerControlPanel"].replace(
        "PT0S", "P3D"
    )
    before = dict(windows)
    capsys.readouterr()
    assert autostart.main(["--check"]) == 1
    assert windows == before
    said = capsys.readouterr().out
    assert "StreetTrackerShowcase: as it should be" in said
    assert "Settings/ExecutionTimeLimit: P3D, should be PT0S" in said


def test_a_refused_task_does_not_hold_up_the_other(
    windows: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    accept = autostart.register

    def register(name: str, xml: str) -> str:
        return "Access is denied." if name == "StreetTrackerShowcase" else accept(name, xml)

    monkeypatch.setattr(autostart, "register", register)
    assert autostart.main([]) == 1
    assert list(windows) == ["StreetTrackerControlPanel"]
    said = capsys.readouterr()
    assert "StreetTrackerShowcase: Windows refused. Access is denied." in said.err
    assert "StreetTrackerControlPanel: created" in said.out


@pytest.mark.parametrize(
    ("on_windows", "git", "venv", "reason"),
    [
        (False, "folder", True, "for the Windows PC"),
        (True, "file", True, "linked worktree"),
        (True, "folder", False, "First run: uv sync"),
        (True, "folder", True, None),
    ],
    ids=["another system", "a worktree", "no venv", "the main checkout"],
)
def test_where_the_tasks_can_be_made(
    on_windows: bool,
    git: str,
    venv: bool,
    reason: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(autostart, "_on_windows", lambda: on_windows)
    if git == "file":
        (tmp_path / ".git").write_text("gitdir: elsewhere")
    else:
        (tmp_path / ".git").mkdir()
    if venv:
        autostart._pythonw(tmp_path).parent.mkdir(parents=True)
        autostart._pythonw(tmp_path).touch()
    said = autostart._why_not_here(tmp_path)
    assert said is None if reason is None else reason in (said or "")


def test_does_nothing_where_they_cannot(
    windows: dict[str, str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(autostart, "_why_not_here", lambda root: "not here")
    assert autostart.main([]) == 2
    assert windows == {}
    assert capsys.readouterr().err == "[autostart] not here.\n"
