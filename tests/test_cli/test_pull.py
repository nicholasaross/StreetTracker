"""Tests for ``streettracker pull``.

The pull CLI is mostly an orchestrator around ``ssh`` and ``scp``.
These tests cover the pure helpers (inventory parsing, scp command
construction, byte formatting) and patch ``subprocess.run`` for the
network-touching paths.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from streettracker.cli import pull
from streettracker.control.progress import make_parser

# A minimal well-formed JPEG: SOI ... EOI. The integrity gate in
# sftp_get_missing only checks the first/last two bytes.
_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01payload\xff\xd9"

_GET_RE = re.compile(r'get -p "([^"]+)"')


def _sftp_stub(
    local_session: Path,
    captured: dict[str, Any],
    *,
    land: set[str] | None = None,
    returncode: int = 0,
) -> Any:
    """Fake ``sftp -b -``: record each batch body and write an intact JPEG
    for every file it asked for, so the caller's landed-count check sees
    them arrive. ``land`` restricts which names actually materialise --
    used to simulate a snap pruned on the device mid-pull."""
    lock = threading.Lock()

    def _run(args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        body = kwargs.get("input", "")
        names = _GET_RE.findall(body)
        with lock:
            captured["args"] = args
            captured.setdefault("bodies", []).append(body)
            captured["input"] = captured.get("input", "") + body
            captured.setdefault("names", []).extend(names)
        for name in names:
            if land is None or name in land:
                (local_session / name).write_bytes(_JPEG)
        return _fake_completed(returncode=returncode)

    return _run


def test_human_bytes_scales_through_units() -> None:
    assert pull.human_bytes(0) == "0.0 B"
    assert pull.human_bytes(512) == "512.0 B"
    assert pull.human_bytes(2048) == "2.0 KB"
    assert pull.human_bytes(5 * 1024 * 1024) == "5.0 MB"
    assert pull.human_bytes(3 * 1024**3) == "3.0 GB"


def test_scp_commands_full_pull_uses_recursive_scp(tmp_path: Path) -> None:
    cmds = pull._scp_commands(
        host="orin",
        user="streettracker",
        key="/k/id",
        remote_path="/srv/output/session_x",
        local_parent=tmp_path,
        only_main=False,
    )
    assert len(cmds) == 1
    args = cmds[0]
    assert args[0] == "scp"
    assert "-r" in args
    assert "streettracker@orin:/srv/output/session_x" in args
    assert str(tmp_path) in args


def test_scp_commands_only_main_uses_pattern_list(tmp_path: Path) -> None:
    cmds = pull._scp_commands(
        host="orin",
        user="streettracker",
        key="/k/id",
        remote_path="/srv/output/session_x",
        local_parent=tmp_path,
        only_main=True,
    )
    # one command per pattern; tiles (<id>.jpg) and person HQ crops excluded,
    # the vehicle HQ crops (the fastest board's pictures) included
    patterns_seen = [c[-2].split(":")[-1].rsplit("/", 1)[-1] for c in cmds]
    assert "*_main_*.jpg" in patterns_seen
    assert "vehicle_*_hq.jpg" in patterns_seen
    assert "*.json" in patterns_seen
    assert "*.jsonl" in patterns_seen
    assert "*_summary.html" in patterns_seen
    assert "index.html" in patterns_seen
    assert "*_hq.jpg" not in patterns_seen
    # session subdir was created
    assert (tmp_path / "session_x").is_dir()


def _fake_completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


def test_find_latest_session_returns_remote_basename() -> None:
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed("session_20260518_141443\n")
        result = pull.find_latest_session("orin", "u", "/k", "/srv/output")
    assert result == "session_20260518_141443"
    # ssh got the right host/user
    args = mock_run.call_args.args[0]
    assert args[0] == "ssh"
    assert "u@orin" in args


def test_find_latest_session_exits_on_empty_listing() -> None:
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed("")
        with pytest.raises(SystemExit):
            pull.find_latest_session("orin", "u", "/k", "/srv/output")


def test_remote_inventory_parses_du_and_find_output() -> None:
    fake_out = "BYTES 1572864\nFILES 42\nMAIN 7\nHQ 14\nJSONL 1\n"
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(fake_out)
        inv = pull.remote_inventory("orin", "u", "/k", "/srv/output/session_x")
    assert inv.bytes == 1572864
    assert inv.files == 42
    assert inv.main_snaps == 7
    assert inv.hq_crops == 14
    assert inv.jsonl == 1


def test_remote_inventory_tolerates_garbage_lines() -> None:
    """Out-of-order or unknown labels are ignored, not fatal."""
    fake_out = "BYTES 100\nUNKNOWN 9999\nMAIN garbage\nFILES 3\n"
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(fake_out)
        inv = pull.remote_inventory("orin", "u", "/k", "/x")
    assert inv.bytes == 100
    assert inv.files == 3
    assert inv.main_snaps == 0


def test_remote_inventory_parses_vehicle_main_split() -> None:
    """VEHMAIN gives the vehicle subset of MAIN (person = main - vehicle)."""
    fake_out = "MAIN 10\nVEHMAIN 4\n"
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(fake_out)
        inv = pull.remote_inventory("orin", "u", "/k", "/x")
    assert inv.main_snaps == 10
    assert inv.vehicle_main_snaps == 4


def test_remote_inventory_parses_main_bytes() -> None:
    """MAINBYTES gives the --only-main payload size for the pull ETA."""
    fake_out = "BYTES 1000\nMAINBYTES 600\nMAIN 4\n"
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(fake_out)
        inv = pull.remote_inventory("orin", "u", "/k", "/x")
    assert inv.bytes == 1000
    assert inv.main_bytes == 600
    assert inv.main_snaps == 4


def test_remote_inventory_parses_vehicle_crop_bytes() -> None:
    """VHQBYTES sizes the vehicle HQ crops (--only-main and --crops-only)."""
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed("MAINBYTES 600\nVHQBYTES 25\n")
        inv = pull.remote_inventory("orin", "u", "/k", "/x")
        assert "-name 'vehicle_*_hq.jpg'" in mock_run.call_args.args[0][-1]
    assert inv.vehicle_hq_bytes == 25


def test_scp_pull_dry_run_does_not_invoke_subprocess(tmp_path: Path) -> None:
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        pull.scp_pull(
            host="orin",
            user="u",
            key="/k",
            remote_path="/srv/output/session_x",
            local_parent=tmp_path,
            only_main=False,
            dry_run=True,
        )
    mock_run.assert_not_called()


def test_scp_pull_runs_scp_when_not_dry_run(tmp_path: Path) -> None:
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(returncode=0)
        pull.scp_pull(
            host="orin",
            user="u",
            key="/k",
            remote_path="/srv/output/session_x",
            local_parent=tmp_path,
            only_main=False,
            dry_run=False,
        )
    assert mock_run.call_count == 1
    assert mock_run.call_args.args[0][0] == "scp"


def test_scp_pull_only_main_tolerates_missing_patterns(tmp_path: Path) -> None:
    """With --only-main, a non-zero scp exit (no files matched a pattern)
    is acceptable — sessions sometimes have no main snaps."""
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(returncode=1)
        pull.scp_pull(
            host="orin",
            user="u",
            key="/k",
            remote_path="/srv/output/session_x",
            local_parent=tmp_path,
            only_main=True,
            dry_run=False,
        )


def test_scp_pull_full_pull_exits_on_scp_failure(tmp_path: Path) -> None:
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(returncode=1)
        with pytest.raises(SystemExit):
            pull.scp_pull(
                host="orin",
                user="u",
                key="/k",
                remote_path="/srv/output/session_x",
                local_parent=tmp_path,
                only_main=False,
                dry_run=False,
            )


def test_main_returns_1_when_key_missing(tmp_path: Path) -> None:
    fake_key = tmp_path / "does_not_exist"
    rc = pull.main(["--key", str(fake_key), "--session", "session_x"])
    assert rc == 1


def test_main_dry_run_end_to_end(tmp_path: Path) -> None:
    """Full happy-path dry-run: key exists, ssh stubbed, no scp invoked."""
    fake_key = tmp_path / "id"
    fake_key.write_text("not-a-real-key")

    def _ssh_stub(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        # remote_inventory; find_latest_session is skipped because we pass --session
        return _fake_completed("BYTES 0\nFILES 0\nMAIN 0\nHQ 0\nJSONL 0\n")

    with patch("streettracker.cli.pull.subprocess.run", side_effect=_ssh_stub):
        rc = pull.main(
            [
                "--key",
                str(fake_key),
                "--session",
                "session_test",
                "--target",
                str(tmp_path / "out"),
                "--dry-run",
            ]
        )
    assert rc == 0


# ----------------------------------------------------------------------
# --skip-existing: incremental pull (name-diff the immutable snaps).


def test_immutable_image_patterns_by_mode() -> None:
    assert pull._immutable_image_patterns(only_main=True) == ("*_main_*.jpg", "vehicle_*_hq.jpg")
    assert pull._immutable_image_patterns(only_main=False) == ("*.jpg",)


def test_remote_entries_uses_find_not_glob_and_parses_mtimes() -> None:
    """Regression: a busy session holds 40k+ snaps, so the enumeration
    must NOT shell-expand ``ls -1 *.jpg`` (overflows ARG_MAX -> silent
    empty -> skip-existing fetches nothing). It must use a server-side
    ``find ... -printf`` that matches the pattern as a single argument --
    and emit the mtime alongside the name so the fetch can be age-ordered."""
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(
            "1784631599.5287271520 vehicle_1_main_1.jpg\n1785179818.7 vehicle_2_main_1.jpg\n"
        )
        entries = pull._remote_entries("orin", "u", "/k", "/srv/output/session_x", "*.jpg")
    assert entries == {
        "vehicle_1_main_1.jpg": pytest.approx(1784631599.528727),
        "vehicle_2_main_1.jpg": pytest.approx(1785179818.7),
    }
    remote_cmd = mock_run.call_args.args[0][-1]  # ssh's trailing command string
    assert "find . -maxdepth 1 -name" in remote_cmd
    assert "-printf" in remote_cmd
    assert "%T@" in remote_cmd  # mtime is what makes oldest-first possible
    assert "ls -1 *.jpg" not in remote_cmd  # the overflow-prone form is gone


def test_remote_entries_skips_malformed_lines() -> None:
    """A line without a stamp/name split, or a non-numeric stamp, is dropped
    rather than crashing the whole enumeration."""
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed(
            "\nnostamp\nnotanumber vehicle_9_main_1.jpg\n123.5 vehicle_1_main_1.jpg\n"
        )
        entries = pull._remote_entries("orin", "u", "/k", "/p", "*.jpg")
    assert entries == {"vehicle_1_main_1.jpg": pytest.approx(123.5)}


def test_stripe_deals_round_robin_preserving_order() -> None:
    """Striping (not contiguous slicing) is what keeps a parallel fetch
    age-ordered overall: each worker walks oldest->newest in step."""
    assert pull._stripe(["a", "b", "c", "d", "e"], 2) == [["a", "c", "e"], ["b", "d"]]
    assert pull._stripe(["a", "b"], 3) == [["a"], ["b"], []]
    assert pull._stripe(["a", "b", "c"], 1) == [["a", "b", "c"]]


def test_sftp_get_missing_fetches_only_new(tmp_path: Path) -> None:
    """The name diff fetches just the remote files absent locally; an
    already-present snap is skipped (immutable -> no re-transfer)."""
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    (local_session / "vehicle_1_main_1.jpg").write_bytes(_JPEG)
    remote = {
        "vehicle_1_main_1.jpg": 100.0,
        "vehicle_2_main_1.jpg": 200.0,
        "vehicle_3_main_1.jpg": 300.0,
    }
    captured: dict[str, Any] = {}

    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_sftp_stub(local_session, captured),
        ),
    ):
        n = pull.sftp_get_missing(
            "orin",
            "u",
            "/k",
            "/srv/output/session_x",
            local_session,
            "*_main_*.jpg",
            dry_run=False,
            jobs=1,
        )
    assert n == 2
    assert captured["args"][0] == "sftp"
    assert "-b" in captured["args"]
    body = captured["input"]
    assert 'get -p "vehicle_2_main_1.jpg"' in body
    assert 'get -p "vehicle_3_main_1.jpg"' in body
    assert "vehicle_1_main_1.jpg" not in body  # already local -> not re-fetched


def test_sftp_get_missing_fetches_oldest_first(tmp_path: Path) -> None:
    """The device prunes snaps by mtime, so the fetch order must be age
    ascending -- an interrupted pull then loses only the newest tail, which
    a re-run can still recover. Remote name order must not leak through."""
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    # Newest snap sorts FIRST alphabetically, so a name sort would invert age.
    remote = {
        "vehicle_1_main_1.jpg": 900.0,  # newest
        "vehicle_2_main_1.jpg": 100.0,  # oldest
        "vehicle_3_main_1.jpg": 500.0,
    }
    captured: dict[str, Any] = {}

    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_sftp_stub(local_session, captured),
        ),
    ):
        pull.sftp_get_missing(
            "orin", "u", "/k", "/p", local_session, "*_main_*.jpg", dry_run=False, jobs=1
        )
    assert captured["names"] == [
        "vehicle_2_main_1.jpg",
        "vehicle_3_main_1.jpg",
        "vehicle_1_main_1.jpg",
    ]


def test_sftp_get_missing_ignores_per_file_errors(tmp_path: Path) -> None:
    """Each get is ``-`` prefixed so a snap pruned between the enumeration
    and its transfer cannot abort the batch and strand every later file."""
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    captured: dict[str, Any] = {}
    with (
        patch("streettracker.cli.pull._remote_entries", return_value={"vehicle_9_main_1.jpg": 1.0}),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_sftp_stub(local_session, captured),
        ),
    ):
        pull.sftp_get_missing(
            "orin", "u", "/k", "/p", local_session, "*_main_*.jpg", dry_run=False, jobs=1
        )
    assert '-get -p "vehicle_9_main_1.jpg"' in captured["input"]


def test_sftp_get_missing_splits_across_parallel_streams(tmp_path: Path) -> None:
    """--jobs N fans the age-ordered list across N sftp connections, striped
    so every stream advances through the age range together."""
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    remote = {f"vehicle_{i}_main_1.jpg": float(i) for i in range(1, 7)}
    captured: dict[str, Any] = {}

    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_sftp_stub(local_session, captured),
        ),
    ):
        n = pull.sftp_get_missing(
            "orin", "u", "/k", "/p", local_session, "*_main_*.jpg", dry_run=False, jobs=3
        )
    assert n == 6
    assert len(captured["bodies"]) == 3  # three separate sftp batches
    batches = [_GET_RE.findall(b) for b in captured["bodies"]]
    assert sorted(sum(batches, [])) == sorted(remote)  # every file dealt exactly once
    # Striped, not sliced: the oldest three land in three different streams.
    assert sorted(b[0] for b in batches) == [
        "vehicle_1_main_1.jpg",
        "vehicle_2_main_1.jpg",
        "vehicle_3_main_1.jpg",
    ]


def test_sftp_get_missing_reports_only_what_landed(tmp_path: Path) -> None:
    """A file pruned on the device mid-pull does not arrive; the return
    count reflects reality rather than the size of the request."""
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    remote = {"vehicle_1_main_1.jpg": 1.0, "vehicle_2_main_1.jpg": 2.0}
    captured: dict[str, Any] = {}

    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_sftp_stub(local_session, captured, land={"vehicle_1_main_1.jpg"}),
        ),
    ):
        n = pull.sftp_get_missing(
            "orin", "u", "/k", "/p", local_session, "*_main_*.jpg", dry_run=False, jobs=1
        )
    assert n == 1  # requested 2, one was pruned away before its get


@pytest.mark.parametrize(
    ("jobs", "count"), [(1, "1 of 1"), (3, "3 of 3")], ids=["one-stream", "three-streams"]
)
def test_sftp_get_missing_ends_the_pull_when_a_stream_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], jobs: int, count: str
) -> None:
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    remote = {f"vehicle_{i}_main_1.jpg": float(i) for i in range(1, 4)}
    stub = _sftp_stub(local_session, {}, land={"vehicle_1_main_1.jpg"}, returncode=255)
    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch("streettracker.cli.pull.subprocess.run", side_effect=stub),
        pytest.raises(SystemExit) as exc,
    ):
        pull.sftp_get_missing(
            "orin", "u", "/k", "/p", local_session, "*_main_*.jpg", dry_run=False, jobs=jobs
        )
    assert exc.value.code == f"[pull] sftp failed ({count} stream(s))"
    # What did not arrive is said first.
    assert "[pull] WARNING: 2 of 3 did not land" in capsys.readouterr().out


def test_is_intact_jpeg_rejects_corruption(tmp_path: Path) -> None:
    ok = tmp_path / "ok.jpg"
    ok.write_bytes(_JPEG)
    assert pull._is_intact_jpeg(ok) is True
    # Full-size zero-filled corpse from an interrupted transfer.
    zeroed = tmp_path / "zeroed.jpg"
    zeroed.write_bytes(b"\x00" * 4096)
    assert pull._is_intact_jpeg(zeroed) is False
    # Header present, EOI missing (tail-truncated mid-write).
    truncated = tmp_path / "truncated.jpg"
    truncated.write_bytes(b"\xff\xd8\xff\xe0" + b"\x11" * 4096)
    assert pull._is_intact_jpeg(truncated) is False
    # Absent file.
    assert pull._is_intact_jpeg(tmp_path / "nope.jpg") is False


def test_sftp_get_missing_refetches_corrupt_local(tmp_path: Path) -> None:
    """A locally-present but corrupt snap (zero-filled / truncated) is
    re-fetched, overwriting the corpse -- name presence alone is not
    trusted. Regression guard for the 2026-07-28 zero-filled-snap bug."""
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    (local_session / "vehicle_1_main_1.jpg").write_bytes(_JPEG)  # intact -> skip
    (local_session / "vehicle_2_main_1.jpg").write_bytes(b"\x00" * 2048)  # zeroed -> refetch
    (local_session / "vehicle_3_main_1.jpg").write_bytes(b"\xff\xd8bad")  # no EOI -> refetch
    remote = {
        "vehicle_1_main_1.jpg": 100.0,
        "vehicle_2_main_1.jpg": 200.0,
        "vehicle_3_main_1.jpg": 300.0,
    }
    captured: dict[str, Any] = {}

    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_sftp_stub(local_session, captured),
        ),
    ):
        n = pull.sftp_get_missing(
            "orin",
            "u",
            "/k",
            "/srv/output/session_x",
            local_session,
            "*_main_*.jpg",
            dry_run=False,
            jobs=1,
        )
    assert n == 2
    body = captured["input"]
    assert 'get -p "vehicle_2_main_1.jpg"' in body  # zeroed re-fetched
    assert 'get -p "vehicle_3_main_1.jpg"' in body  # truncated re-fetched
    assert "vehicle_1_main_1.jpg" not in body  # intact -> not re-fetched


def test_sftp_get_missing_nothing_new_skips_sftp(tmp_path: Path) -> None:
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    (local_session / "vehicle_1_main_1.jpg").write_bytes(_JPEG)
    with (
        patch("streettracker.cli.pull._remote_entries", return_value={"vehicle_1_main_1.jpg": 1.0}),
        patch("streettracker.cli.pull.subprocess.run") as mock_run,
    ):
        n = pull.sftp_get_missing(
            "orin",
            "u",
            "/k",
            "/p",
            local_session,
            "*_main_*.jpg",
            dry_run=False,
        )
    assert n == 0
    mock_run.assert_not_called()


def test_sftp_get_missing_dry_run_skips_transfer(tmp_path: Path) -> None:
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    with (
        patch("streettracker.cli.pull._remote_entries", return_value={"vehicle_9_main_1.jpg": 1.0}),
        patch("streettracker.cli.pull.subprocess.run") as mock_run,
    ):
        n = pull.sftp_get_missing(
            "orin",
            "u",
            "/k",
            "/p",
            local_session,
            "*_main_*.jpg",
            dry_run=True,
        )
    assert n == 0
    mock_run.assert_not_called()


def test_skip_existing_pull_routes_images_to_sftp_metadata_to_scp(tmp_path: Path) -> None:
    """Immutable snaps go through the sftp name-diff; mutable JSON/jsonl/
    HTML are re-fetched in full via scp."""
    scp_targets: list[str] = []

    def _capture_scp(args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        scp_targets.append(args[-2])  # "user@host:remote/<pattern>"
        return _fake_completed(returncode=0)

    with (
        patch("streettracker.cli.pull.sftp_get_missing", return_value=3) as mock_sftp,
        patch("streettracker.cli.pull.subprocess.run", side_effect=_capture_scp),
    ):
        pull.skip_existing_pull(
            "orin",
            "u",
            "/k",
            "/srv/output/session_x",
            tmp_path,
            only_main=True,
            dry_run=False,
        )
    # the immutable globs: the 4K snaps, then the vehicle HQ crops
    assert [c.args[-1] for c in mock_sftp.call_args_list] == ["*_main_*.jpg", "vehicle_*_hq.jpg"]
    scp_patterns = [t.rsplit("/", 1)[-1] for t in scp_targets]
    assert scp_patterns == ["*.json", "*.jsonl", "*_summary.html", "index.html"]


def test_main_skip_existing_dry_run(tmp_path: Path) -> None:
    """--skip-existing dry-run happy path returns 0 and transfers nothing."""
    fake_key = tmp_path / "id"
    fake_key.write_text("not-a-real-key")

    def _ssh_stub(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        # remote_inventory + the find inside _remote_entries both land here.
        return _fake_completed("BYTES 0\nFILES 0\nMAIN 0\nHQ 0\nJSONL 0\n")

    with patch("streettracker.cli.pull.subprocess.run", side_effect=_ssh_stub):
        rc = pull.main(
            [
                "--key",
                str(fake_key),
                "--session",
                "session_test",
                "--target",
                str(tmp_path / "out"),
                "--only-main",
                "--skip-existing",
                "--dry-run",
            ]
        )
    assert rc == 0


def test_main_crops_only_fetches_vehicle_crops_and_no_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--crops-only name-diffs just the vehicle HQ crops: no snaps, and no
    metadata scp that would overwrite an enriched session's data.json."""
    fake_key = tmp_path / "id"
    fake_key.write_text("not-a-real-key")
    with (
        patch("streettracker.cli.pull.subprocess.run") as mock_run,
        patch("streettracker.cli.pull.sftp_get_missing", return_value=7) as mock_sftp,
    ):
        mock_run.return_value = _fake_completed("MAINBYTES 600\nVHQBYTES 25\n")
        rc = pull.main(
            [
                "--key",
                str(fake_key),
                "--session",
                "session_test",
                "--target",
                str(tmp_path / "out"),
                "--crops-only",
            ]
        )
    assert rc == 0
    assert [c.args[-1] for c in mock_sftp.call_args_list] == ["vehicle_*_hq.jpg"]
    assert mock_sftp.call_args.args[4] == (tmp_path / "out" / "session_test").resolve()
    # the only ssh/scp call is the inventory -- nothing copies metadata
    assert all(c.args[0][0] == "ssh" for c in mock_run.call_args_list)
    out = capsys.readouterr().out
    assert "size_bytes: 25" in out  # the panel's ETA counts just the crops
    assert "skip-existing: 7 new image(s) fetched" in out


def test_main_only_main_size_counts_vehicle_crops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_key = tmp_path / "id"
    fake_key.write_text("not-a-real-key")
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed("BYTES 9000\nMAINBYTES 600\nVHQBYTES 25\n")
        pull.main(["--key", str(fake_key), "--session", "s", "--only-main", "--dry-run"])
    assert "size_bytes: 625" in capsys.readouterr().out


def test_crops_only_and_only_main_are_exclusive(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        pull.main(["--key", str(tmp_path), "--only-main", "--crops-only"])


# ----------------------------------------------------------------------
# What it prints. The control panel reads these lines.


def _device_stub(local_session: Path, snaps: dict[str, dict[str, float]], inventory: str) -> Any:
    """Stand-in for the device behind ``ssh``, ``sftp`` and ``scp``. It answers
    the inventory and each pattern's listing (``snaps``: pattern -> name ->
    mtime), lands an intact JPEG for every file ``sftp`` asks for, and copies
    a summary page when ``scp`` fetches the metadata."""

    def _run(args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        tool = args[0]
        if tool == "ssh":
            cmd = args[-1]
            if "du -sb" in cmd:
                return _fake_completed(inventory)
            for pattern, entries in snaps.items():
                if f"-name '{pattern}' -printf '%T@ %f" in cmd:
                    listing = "".join(f"{mtime} {name}\n" for name, mtime in entries.items())
                    return _fake_completed(listing)
            raise AssertionError(f"unexpected ssh command: {cmd}")
        if tool == "sftp":
            for name in _GET_RE.findall(kwargs["input"]):
                (local_session / name).write_bytes(_JPEG)
            return _fake_completed()
        if tool == "scp":
            if args[-2].endswith("/*_summary.html"):
                (local_session / f"{local_session.name}_summary.html").write_text("<html></html>")
            return _fake_completed()
        raise AssertionError(f"unexpected command: {args}")

    return _run


def test_main_output_drives_the_panels_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pull as the panel runs it (``--only-main --skip-existing``) against a
    stand-in device. The panel takes the session, the target and the byte
    total from the opening lines, so it can watch the local directory fill;
    then each pattern's counts and the closing lines."""
    fake_key = tmp_path / "id"
    fake_key.write_text("not-a-real-key")
    session = "session_20261101_080000"
    local_session = (tmp_path / "out" / session).resolve()
    local_session.mkdir(parents=True)
    (local_session / "vehicle_1_main_1.jpg").write_bytes(_JPEG)  # pulled earlier
    snaps = {
        "*_main_*.jpg": {
            "vehicle_1_main_1.jpg": 100.0,
            "vehicle_1_main_2.jpg": 101.0,
            "vehicle_2_main_1.jpg": 102.0,
            "person_3_main_1.jpg": 103.0,
        },
        "vehicle_*_hq.jpg": {"vehicle_1_hq.jpg": 100.0, "vehicle_2_hq.jpg": 102.0},
    }
    inventory = (
        "BYTES 9000\nFILES 12\nMAIN 4\nVEHMAIN 3\nMAINBYTES 600\nVHQBYTES 25\nHQ 3\nJSONL 2\n"
    )
    stub = _device_stub(local_session, snaps, inventory)
    with patch("streettracker.cli.pull.subprocess.run", side_effect=stub):
        rc = pull.main(
            [
                "--key",
                str(fake_key),
                "--session",
                session,
                "--target",
                str(tmp_path / "out"),
                "--only-main",
                "--skip-existing",
            ]
        )
    assert rc == 0
    lines = capsys.readouterr().out.splitlines()
    sized = lines.index("[pull] size_bytes: 625")
    assert not any("new" in line for line in lines[: sized + 1])  # nothing fetched yet

    # The watch directive is complete before the first file is fetched.
    parser = make_parser("pull")
    for line in lines[: sized + 1]:
        parser.feed(line)
    watch = parser.progress.metrics["watch"]
    assert Path(watch["path"]) == local_session
    assert watch["total_bytes"] == 625
    assert parser.progress.phase == "sizing"

    for line in lines[sized + 1 :]:
        parser.feed(line)
    parser.finish(0)
    done = parser.progress
    metrics = done.metrics
    assert metrics["session"] == session
    assert Path(metrics["target"]) == local_session.parent
    assert (metrics["remote_size_h"], metrics["remote_files"]) == ("8.8 KB", 12)
    assert metrics["patterns"] == {
        "*_main_*.jpg": {"remote": 4, "local": 1, "new": 3},
        "vehicle_*_hq.jpg": {"remote": 2, "local": 0, "new": 2},
    }
    assert metrics["new_total"] == 5 and metrics["new_fetched"] == 5
    assert done.phase == "done" and done.ok is True
    # "open:" is printed after "done"; it does not replace the summary.
    assert lines[-1].startswith("[pull] open:")
    assert done.summary == f"[pull] done -> {local_session}"


def test_sftp_batch_drops_the_per_file_echo() -> None:
    """sftp echoes every batch command to stdout; a 14k-file pull buried the
    panel's log in ``sftp> -get`` lines. stdout is dropped, stderr kept."""
    with patch("streettracker.cli.pull.subprocess.run") as mock_run:
        mock_run.return_value = _fake_completed()
        pull._run_sftp_batch("orin", "u", "/k", "/p", Path("x"), ["a.jpg"])
    kwargs = mock_run.call_args.kwargs
    assert kwargs["stdout"] is subprocess.DEVNULL
    assert "stderr" not in kwargs


def _device_copy_stub(
    local_session: Path, remote: dict[str, float], payload: dict[str, bytes]
) -> Any:
    """Fake sftp that copies each requested file as the device holds it,
    stamping the device mtime the way ``get -p`` does on completion."""

    def _run(args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        for name in _GET_RE.findall(kwargs.get("input", "")):
            if name in payload:
                path = local_session / name
                path.write_bytes(payload[name])
                os.utime(path, (int(remote[name]), int(remote[name])))
        return _fake_completed()

    return _run


def test_sftp_get_missing_separates_device_damaged_from_lost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that is 0 bytes on the device itself (being written when the
    power went, 2026-10-23) is reported as such, not as "re-run to retry";
    a file that never arrived still is."""
    local_session = tmp_path / "session_x"
    local_session.mkdir()
    remote = {
        "vehicle_1_main_1.jpg": 1792731269.3,  # fine
        "vehicle_2_main_1.jpg": 1792731270.9,  # 0 bytes on the device
        "vehicle_3_main_1.jpg": 1792731271.0,  # pruned before its get
    }
    payload = {"vehicle_1_main_1.jpg": _JPEG, "vehicle_2_main_1.jpg": b""}
    # A corpse from an earlier killed transfer: corrupt, no device mtime.
    (local_session / "vehicle_3_main_1.jpg").write_bytes(b"\x00" * 64)
    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_device_copy_stub(local_session, remote, payload),
        ),
    ):
        n = pull.sftp_get_missing(
            "orin", "u", "/k", "/p", local_session, "*_main_*.jpg", dry_run=False, jobs=1
        )
    out = capsys.readouterr().out
    assert n == 1
    assert "NOTE: 1 of 3 are empty or truncated on the device itself" in out
    assert "vehicle_2_main_1.jpg" in out
    assert "WARNING: 1 of 3 did not land" in out


def test_sftp_get_missing_device_damage_alone_is_not_flagged_as_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The panel's issue scanner keys off "error": nothing to fix -> no flag."""
    from streettracker.control.prompts import summarize_issue

    local_session = tmp_path / "session_x"
    local_session.mkdir()
    remote = {"vehicle_28768_hq.jpg": 1792731274.6}
    with (
        patch("streettracker.cli.pull._remote_entries", return_value=remote),
        patch(
            "streettracker.cli.pull.subprocess.run",
            side_effect=_device_copy_stub(local_session, remote, {"vehicle_28768_hq.jpg": b""}),
        ),
    ):
        pull.sftp_get_missing(
            "orin", "u", "/k", "/p", local_session, "vehicle_*_hq.jpg", dry_run=False, jobs=1
        )
    out = capsys.readouterr().out
    assert "WARNING" not in out
    assert summarize_issue(0, out.splitlines()) is None


def test_live_sessions_reads_the_runtimes_open_logs() -> None:
    out = (
        "/home/st/output/session_20261023_061647/session_20261023_061647_events.jsonl\n"
        "/home/st/output/session_20261023_061647/session_20261023_061647_ir_events.jsonl\n"
        "END\n"
    )
    with patch("streettracker.cli.pull.subprocess.run", return_value=_fake_completed(out)):
        assert pull.live_sessions("orin", "u", "/k") == {"session_20261023_061647"}
    with patch("streettracker.cli.pull.subprocess.run", return_value=_fake_completed("END\n")):
        assert pull.live_sessions("orin", "u", "/k") == set()  # service down
    with patch(
        "streettracker.cli.pull.subprocess.run", return_value=_fake_completed("", returncode=255)
    ):
        assert pull.live_sessions("orin", "u", "/k") is None  # could not ask


def _crashed_session(tmp_path: Path) -> Path:
    d = tmp_path / "session_20261021_161948"
    d.mkdir()
    rec = {
        "track_id": 2,
        "class_name": "car",
        "time_start_unix": 1792595990.0,
        "time_end_unix": 1792595996.0,
    }
    (d / "session_20261021_161948_events.jsonl").write_text(json.dumps(rec) + "\n")
    return d


def test_recover_if_crashed_rebuilds_a_closed_session(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _crashed_session(tmp_path)
    with patch("streettracker.cli.pull.live_sessions", return_value={"session_20261023_061647"}):
        pull.recover_if_crashed("orin", "u", "/k", d.name, d)
    assert (d / f"{d.name}_data.json").exists()
    assert (d / f"{d.name}_meta.json").exists()
    out = capsys.readouterr().out
    assert "ended without a clean shutdown" in out
    assert "error" not in out.lower()


def test_recover_if_crashed_leaves_the_live_session_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It says so, too: a silent pull of the live session looks complete, and
    on 2026-12-11 the next click was to enrich it."""
    from streettracker.control.prompts import summarize_issue

    d = _crashed_session(tmp_path)
    with patch("streettracker.cli.pull.live_sessions", return_value={d.name}):
        pull.recover_if_crashed("orin", "u", "/k", d.name, d)
    assert not (d / f"{d.name}_data.json").exists()
    out = capsys.readouterr().out
    assert f"still recording {d.name}" in out and "roll" in out
    assert summarize_issue(0, out.splitlines()) is None  # a note, not a problem with the pull


def test_recover_if_crashed_asks_the_operator_when_the_device_cannot_say(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _crashed_session(tmp_path)
    with patch("streettracker.cli.pull.live_sessions", return_value=None):
        pull.recover_if_crashed("orin", "u", "/k", d.name, d)
    assert not (d / f"{d.name}_data.json").exists()
    assert "streettracker recover-session" in capsys.readouterr().out


def test_recover_if_crashed_skips_a_finalised_session(tmp_path: Path) -> None:
    d = _crashed_session(tmp_path)
    (d / f"{d.name}_data.json").write_text("[]")
    with patch("streettracker.cli.pull.live_sessions") as mock_live:
        pull.recover_if_crashed("orin", "u", "/k", d.name, d)
    mock_live.assert_not_called()  # no ssh round-trip for the normal case
