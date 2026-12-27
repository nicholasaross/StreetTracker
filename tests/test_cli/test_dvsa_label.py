"""DVSA label CLI tests.

The point is to lock down the per-session JSON shape + the
incremental-resume semantics (don't burn API budget re-querying a
plate we already have), without touching the live DVSA API. The
DvsaClient itself is exercised separately in
``tests/test_analysis/test_dvsa.py``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest

from streettracker.analysis.dvsa import MotLookupResult
from streettracker.cli import dvsa_label
from streettracker.control.progress import estimate_eta, make_parser

from ..record_shapes import assert_files_fit

# ----------------------------------------------------------------------
# Top-level dispatcher routes the subcommand.


def test_top_level_help_lists_dvsa_label() -> None:
    from streettracker.cli import _HELP

    assert "dvsa-label" in _HELP


def test_dvsa_label_help_returns_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        dvsa_label.main(["--help"])
    assert exc.value.code == 0


# ----------------------------------------------------------------------
# _collect_plate_requests groups by plate, filters by conf threshold.


def test_collect_plate_requests_groups_split_tracks() -> None:
    """BotSORT often splits a single physical car into multiple
    track_ids -- the FD61PVX failure mode. The accumulator must
    aggregate by plate so we bill DVSA once per car, not once per track."""
    by_track = {
        "tracks": [
            {
                "track_id": 1,
                "best_preferred": {
                    "track_id": 1,
                    "snap_index": 1,
                    "image": "x.jpg",
                    "ocr_text": "AE13SJX",
                    "ocr_conf": 0.99,
                    "det_conf": 0.9,
                },
            },
            {
                "track_id": 2,
                "best_preferred": {
                    "track_id": 2,
                    "snap_index": 1,
                    "image": "y.jpg",
                    "ocr_text": "AE13SJX",
                    "ocr_conf": 0.95,
                    "det_conf": 0.9,
                },
            },
            {
                "track_id": 3,
                "best_preferred": {
                    "track_id": 3,
                    "snap_index": 1,
                    "image": "z.jpg",
                    "ocr_text": "LD22BMG",
                    "ocr_conf": 0.97,
                    "det_conf": 0.9,
                },
            },
        ]
    }
    reqs, skipped = dvsa_label._collect_plate_requests(by_track, conf_threshold=0.9)
    by_plate = {r.plate: r for r in reqs}
    assert set(by_plate) == {"AE13SJX", "LD22BMG"}
    # Two tracks collapsed onto AE13SJX; highest conf preserved.
    assert sorted(by_plate["AE13SJX"].track_ids) == [1, 2]
    assert by_plate["AE13SJX"].plate_conf == pytest.approx(0.99)
    assert skipped == []


def test_collect_plate_requests_drops_below_threshold() -> None:
    by_track = {
        "tracks": [
            {
                "track_id": 1,
                "best_preferred": {
                    "track_id": 1,
                    "snap_index": 1,
                    "image": "x.jpg",
                    "ocr_text": "AE13SJX",
                    "ocr_conf": 0.85,
                    "det_conf": 0.9,
                },
            },
            {
                "track_id": 2,
                "best_preferred": {
                    "track_id": 2,
                    "snap_index": 1,
                    "image": "y.jpg",
                    "ocr_text": "LD22BMG",
                    "ocr_conf": 0.95,
                    "det_conf": 0.9,
                },
            },
        ]
    }
    reqs, skipped = dvsa_label._collect_plate_requests(by_track, conf_threshold=0.9)
    assert [r.plate for r in reqs] == ["LD22BMG"]
    assert skipped == []


def test_collect_plate_requests_normalises_plate_string() -> None:
    """OCR may emit lowercase or spaced plate variants; group them."""
    by_track = {
        "tracks": [
            {
                "track_id": 1,
                "best_preferred": {
                    "track_id": 1,
                    "snap_index": 1,
                    "image": "x.jpg",
                    "ocr_text": "ae13 sjx",
                    "ocr_conf": 0.99,
                    "det_conf": 0.9,
                },
            },
            {
                "track_id": 2,
                "best_preferred": {
                    "track_id": 2,
                    "snap_index": 1,
                    "image": "y.jpg",
                    "ocr_text": "AE13SJX",
                    "ocr_conf": 0.95,
                    "det_conf": 0.9,
                },
            },
        ]
    }
    reqs, skipped = dvsa_label._collect_plate_requests(by_track, conf_threshold=0.9)
    assert len(reqs) == 1
    assert reqs[0].plate == "AE13SJX"
    assert sorted(reqs[0].track_ids) == [1, 2]
    assert skipped == []


# ----------------------------------------------------------------------
# Canonical-shape filter.


def test_collect_plate_requests_skips_non_canonical_by_default() -> None:
    """The 2026-05-29 re-soak smoke test surfaced OCR garbage like
    ``123889`` and ``1157WHT`` -- 291 of 508 distinct 'high-conf
    reads'. The default filter routes them into ``skipped`` rather
    than billing DVSA for a guaranteed 404."""
    by_track = {
        "tracks": [
            {
                "track_id": 1,
                "best_preferred": {
                    "track_id": 1,
                    "snap_index": 1,
                    "image": "x.jpg",
                    "ocr_text": "AE13SJX",
                    "ocr_conf": 0.99,
                    "det_conf": 0.9,
                },
            },
            {
                "track_id": 2,
                "best_preferred": {
                    "track_id": 2,
                    "snap_index": 1,
                    "image": "y.jpg",
                    "ocr_text": "123889",
                    "ocr_conf": 0.99,
                    "det_conf": 0.9,
                },
            },
            {
                "track_id": 3,
                "best_preferred": {
                    "track_id": 3,
                    "snap_index": 1,
                    "image": "z.jpg",
                    "ocr_text": "1157WHT",
                    "ocr_conf": 0.95,
                    "det_conf": 0.9,
                },
            },
        ]
    }
    reqs, skipped = dvsa_label._collect_plate_requests(by_track, conf_threshold=0.9)
    assert [r.plate for r in reqs] == ["AE13SJX"]
    assert skipped == ["1157WHT", "123889"]


def test_collect_plate_requests_include_non_canonical_keeps_everything() -> None:
    """``canonical_only=False`` recovers the pre-filter behaviour for
    operators chasing trade plates / NI plates / similar edge cases."""
    by_track = {
        "tracks": [
            {
                "track_id": 1,
                "best_preferred": {
                    "track_id": 1,
                    "snap_index": 1,
                    "image": "y.jpg",
                    "ocr_text": "123889",
                    "ocr_conf": 0.99,
                    "det_conf": 0.9,
                },
            },
        ]
    }
    reqs, skipped = dvsa_label._collect_plate_requests(
        by_track, conf_threshold=0.9, canonical_only=False
    )
    assert [r.plate for r in reqs] == ["123889"]
    assert skipped == []


def test_collect_plate_requests_accepts_prefix_format() -> None:
    """1983-2001 prefix plates (e.g. ``X123 ABC``) should pass the
    filter -- there are still ~2.7M of these on the road."""
    by_track = {
        "tracks": [
            {
                "track_id": 1,
                "best_preferred": {
                    "track_id": 1,
                    "snap_index": 1,
                    "image": "x.jpg",
                    "ocr_text": "X123ABC",
                    "ocr_conf": 0.99,
                    "det_conf": 0.9,
                },
            },
        ]
    }
    reqs, skipped = dvsa_label._collect_plate_requests(by_track, conf_threshold=0.9)
    assert [r.plate for r in reqs] == ["X123ABC"]
    assert skipped == []


def test_collect_plate_requests_accepts_suffix_format() -> None:
    """1963-1983 suffix plates (e.g. ``ABC 123X``) -- rare but real
    on classics."""
    by_track = {
        "tracks": [
            {
                "track_id": 1,
                "best_preferred": {
                    "track_id": 1,
                    "snap_index": 1,
                    "image": "x.jpg",
                    "ocr_text": "ABC123X",
                    "ocr_conf": 0.99,
                    "det_conf": 0.9,
                },
            },
        ]
    }
    reqs, skipped = dvsa_label._collect_plate_requests(by_track, conf_threshold=0.9)
    assert [r.plate for r in reqs] == ["ABC123X"]
    assert skipped == []


# ----------------------------------------------------------------------
# Top-level main(): bail-early branches.


def test_main_returns_2_when_by_track_missing(tmp_path: Path) -> None:
    session = tmp_path / "session_demo"
    session.mkdir()
    rc = dvsa_label.main([str(session), "--config", str(tmp_path / "nope.json")])
    assert rc == 2


def test_main_returns_2_when_config_missing(tmp_path: Path) -> None:
    session = tmp_path / "session_demo"
    session.mkdir()
    (session / "session_demo_alpr_by_track.json").write_text(json.dumps({"tracks": []}))
    rc = dvsa_label.main([str(session), "--config", str(tmp_path / "nope.json")])
    assert rc == 2


# ----------------------------------------------------------------------
# Happy path: end-to-end via a mocked DvsaClient.


def _write_minimal_session(tmp_path: Path) -> Path:
    """Build a session_dir with an alpr_by_track.json + a dvsa.json
    credential file. Returns the session_dir path."""
    session = tmp_path / "session_demo"
    session.mkdir()
    (session / "session_demo_alpr_by_track.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {
                        "track_id": 1,
                        "best_preferred": {
                            "track_id": 1,
                            "snap_index": 1,
                            "image": "x.jpg",
                            "ocr_text": "AE13SJX",
                            "ocr_conf": 0.99,
                            "det_conf": 0.9,
                        },
                    },
                    {
                        "track_id": 2,
                        "best_preferred": {
                            "track_id": 2,
                            "snap_index": 1,
                            "image": "y.jpg",
                            "ocr_text": "LD22BMG",
                            "ocr_conf": 0.97,
                            "det_conf": 0.9,
                        },
                    },
                ]
            }
        )
    )
    cfg = tmp_path / "dvsa.json"
    cfg.write_text(
        json.dumps(
            {
                "x_api_key": "k",
                "oauth": {
                    "client_id": "cid",
                    "client_secret": "sec",
                    "token_url": "https://example.invalid/t",
                    "scope": "https://example.invalid/.default",
                },
            }
        )
    )
    return session


def _porsche_result(plate: str = "AE13SJX") -> MotLookupResult:
    return MotLookupResult(
        registration=plate,
        make="PORSCHE",
        model="911",
        year=2013,
        primary_colour="Black",
        fuel_type="Petrol",
        engine_size_cc=3800,
        looked_up_at="2026-05-29T16:00:00+00:00",
    )


def test_main_writes_labels_file_with_session_summary(tmp_path: Path) -> None:
    session = _write_minimal_session(tmp_path)
    cfg_path = tmp_path / "dvsa.json"

    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        rc = dvsa_label.main([str(session), "--config", str(cfg_path)])

    assert rc == 0
    out_path = session / "session_demo_dvsa_labels.json"
    payload = json.loads(out_path.read_text())
    assert payload["session"] == "session_demo"
    assert payload["n_high_conf_plates"] == 2
    assert payload["n_labelled"] == 2
    assert_files_fit(session, "dvsa_labels")
    assert payload["n_unknown"] == 0
    assert set(payload["labels"]) == {"AE13SJX", "LD22BMG"}
    assert payload["labels"]["AE13SJX"]["make"] == "PORSCHE"
    assert payload["labels"]["AE13SJX"]["year"] == 2013


def test_main_uses_and_records_the_shared_plate_gate(
    tmp_path: Path, _isolated_plate_conf_config: Path
) -> None:
    # configs/alpr.json at 0.98: of AE13SJX (0.99) and LD22BMG (0.97)
    # only the first clears the gate; the harvest records the gate used.
    session = _write_minimal_session(tmp_path)
    _isolated_plate_conf_config.parent.mkdir(parents=True)
    _isolated_plate_conf_config.write_text(json.dumps({"plate_conf_threshold": 0.98}))
    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        cls.return_value.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        rc = dvsa_label.main([str(session), "--config", str(tmp_path / "dvsa.json")])
    assert rc == 0
    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert set(payload["labels"]) == {"AE13SJX"}
    assert payload["conf_threshold"] == 0.98

    # --conf-threshold overrides the config for one run.
    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        cls.return_value.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        dvsa_label.main(
            [str(session), "--config", str(tmp_path / "dvsa.json"), "--conf-threshold", "0.95"]
        )
    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert set(payload["labels"]) == {"AE13SJX", "LD22BMG"}
    assert payload["conf_threshold"] == 0.95


def test_main_refuses_a_malformed_plate_gate_config(
    tmp_path: Path, _isolated_plate_conf_config: Path
) -> None:
    session = _write_minimal_session(tmp_path)
    _isolated_plate_conf_config.parent.mkdir(parents=True)
    _isolated_plate_conf_config.write_text(json.dumps({"plate_conf_treshold": 0.8}))
    rc = dvsa_label.main([str(session), "--config", str(tmp_path / "dvsa.json")])
    assert rc == 2
    assert not (session / "session_demo_dvsa_labels.json").exists()


def test_main_records_unknown_plates_when_dvsa_returns_none(tmp_path: Path) -> None:
    session = _write_minimal_session(tmp_path)
    cfg_path = tmp_path / "dvsa.json"

    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.side_effect = [None, _porsche_result("LD22BMG")]
        rc = dvsa_label.main([str(session), "--config", str(cfg_path)])

    assert rc == 0
    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert payload["n_labelled"] == 1
    assert payload["n_unknown"] == 1
    # The 404 plate (AE13SJX in this scenario) lands in unknown.
    assert payload["unknown"] == ["AE13SJX"]
    assert "AE13SJX" not in payload["labels"]


# ----------------------------------------------------------------------
# What it prints. The control panel reads these lines.


@pytest.mark.parametrize("combined", [False, True], ids=["confidence-gate", "combined-gate"])
def test_main_output_drives_the_panels_progress(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    _isolated_plate_conf_config: Path,
    combined: bool,
) -> None:
    """The header line tells the panel how many plates passed the gate, the
    count lines how far the lookups have got, and the closing line the tally.
    The header was reworded on 2026-10-04 (the combined plate gate) and the
    panel's pattern was not, so until 2026-11-15 these jobs ran with no
    total. Both gates are run because the header describes the gate in use."""
    session = _write_minimal_session(tmp_path)
    if combined:  # the live setting, with another snap agreeing on each read
        _isolated_plate_conf_config.parent.mkdir(parents=True)
        _isolated_plate_conf_config.write_text(json.dumps({"plate_gate": "combined"}))
        by_track_path = session / "session_demo_alpr_by_track.json"
        by_track = json.loads(by_track_path.read_text())
        for track in by_track["tracks"]:
            track["best_preferred"]["n_agree"] = 1
        by_track_path.write_text(json.dumps(by_track))
    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        cls.return_value.lookup_plate.side_effect = [None, _porsche_result("LD22BMG")]
        assert dvsa_label.main([str(session), "--config", str(tmp_path / "dvsa.json")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("[dvsa-label] 2 distinct plates passing the gate (")
    assert ("(combined: " in lines[0]) is combined
    assert lines[0].endswith(" across 2 tracks")

    assert lines[1:3] == ["[dvsa-label] 0/2 looked up", "[dvsa-label] 2/2 looked up"]

    parser = make_parser("dvsa-label")
    parser.feed(lines[0])
    assert (parser.progress.total, parser.progress.phase) == (2, "looking up")
    assert parser.progress.current is None
    parser.feed(lines[1])
    assert (parser.progress.current, parser.progress.frac) == (0, 0.0)
    for line in lines[2:]:
        parser.feed(line)
    parser.finish(0)
    done = parser.progress
    assert (done.current, done.total, done.frac) == (2, 2, 1.0)
    assert done.metrics == {"labelled": 1, "unknown": 1}
    assert done.phase == "done" and done.ok is True
    assert done.summary == lines[-1]
    assert done.summary.startswith(
        f"[dvsa-label] wrote {session / 'session_demo_dvsa_labels.json'}"
    )


def _write_session_with_plates(tmp_path: Path, n: int) -> Path:
    """A session whose rollup holds ``n`` tracks, each with a plate of its own
    (AB10CDE, AB11CDE, ...), and the credential file beside it."""
    session = _write_minimal_session(tmp_path)
    tracks = [
        {
            "track_id": i + 1,
            "best_preferred": {
                "track_id": i + 1,
                "snap_index": 1,
                "image": f"vehicle_{i + 1}_main_1.jpg",
                "ocr_text": f"AB{10 + i}CDE",
                "ocr_conf": 0.99,
                "det_conf": 0.9,
            },
        }
        for i in range(n)
    ]
    (session / "session_demo_alpr_by_track.json").write_text(json.dumps({"tracks": tracks}))
    return session


def _harvest(
    session: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lookup: Callable[[str], MotLookupResult | None],
    *extra: str,
) -> tuple[list[str], list[str]]:
    """Run the command with ``lookup`` in place of the DVSA call. Returns the
    lines it printed and the plates it looked up, in order."""
    asked: list[str] = []

    def _lookup(plate: str) -> MotLookupResult | None:
        asked.append(plate)
        return lookup(plate)

    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        cls.return_value.lookup_plate.side_effect = _lookup
        argv = [str(session), "--config", str(tmp_path / "dvsa.json"), *extra]
        assert dvsa_label.main(argv) == 0
    return capsys.readouterr().out.splitlines(), asked


def _bar_states(lines: list[str]) -> list[tuple[int | None, int | None, str]]:
    """What the panel's bar shows as it reads ``lines``: each distinct
    (current, total, phase), in order."""
    parser = make_parser("dvsa-label")
    states: list[tuple[int | None, int | None, str]] = []
    for line in lines:
        parser.feed(line)
        state = (parser.progress.current, parser.progress.total, parser.progress.phase)
        if not states or states[-1] != state:
            states.append(state)
    return states


def _flaky_register(plate: str) -> MotLookupResult | None:
    """DVSA for the 30-plate session: one lookup fails, three plates are not
    on the register, the rest resolve."""
    if plate == "AB17CDE":
        raise ConnectionError("no route to host")
    return None if plate.endswith("0CDE") else _porsche_result(plate)


def test_lookup_count_moves_the_panels_bar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The count is printed before the first lookup, every 25 and after the
    last, and a lookup that fails is still counted, so the bar reaches the
    end."""
    session = _write_session_with_plates(tmp_path, 30)
    lines, asked = _harvest(session, tmp_path, capsys, _flaky_register)
    assert len(asked) == 30
    assert [line for line in lines if line.endswith(" looked up")] == [
        "[dvsa-label] 0/30 looked up",
        "[dvsa-label] 25/30 looked up",
        "[dvsa-label] 30/30 looked up",
    ]
    assert _bar_states(lines) == [
        (None, 30, "looking up"),
        (0, 30, "looked up 0/30"),
        (25, 30, "looked up 25/30"),
        (30, 30, "looked up 30/30"),
        (30, 30, "done"),
    ]
    assert estimate_eta(25, 30, 50.0) == 10.0  # the panel can now give an ETA
    assert lines[-1].endswith(
        "26 labelled, 3 unknown, 0 skipped (non-canonical), 1 api errors "
        "(26 new labels + 3 new unknown this run)"
    )


def test_lookup_count_is_of_lookups_not_of_plates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second run asks DVSA only about the plate whose lookup failed. The
    bar covers that one lookup, not the 30 plates the header reports."""
    session = _write_session_with_plates(tmp_path, 30)
    _harvest(session, tmp_path, capsys, _flaky_register)
    lines, asked = _harvest(session, tmp_path, capsys, _porsche_result)
    assert asked == ["AB17CDE"]
    assert lines[0].startswith("[dvsa-label] 30 distinct plates passing the gate (")
    assert _bar_states(lines) == [
        (None, 30, "looking up"),
        (0, 1, "looked up 0/1"),
        (1, 1, "looked up 1/1"),
        (1, 1, "done"),
    ]


def test_a_run_with_nothing_to_look_up_prints_no_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every plate is already in the labels file: no lookups, no count line,
    and the closing tally fills the bar."""
    session = _write_session_with_plates(tmp_path, 30)
    _harvest(session, tmp_path, capsys, _porsche_result)
    lines, asked = _harvest(session, tmp_path, capsys, _porsche_result)
    assert asked == []
    assert not [line for line in lines if "looked up" in line]
    assert _bar_states(lines) == [(None, 30, "looking up"), (30, 30, "done")]


def test_lookup_count_follows_the_limit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    session = _write_session_with_plates(tmp_path, 30)
    lines, asked = _harvest(session, tmp_path, capsys, _porsche_result, "--limit", "10")
    assert len(asked) == 10
    assert [line for line in lines if line.endswith(" looked up")] == [
        "[dvsa-label] 0/10 looked up",
        "[dvsa-label] 10/10 looked up",
    ]


def test_a_negative_limit_looks_nothing_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _write_session_with_plates(tmp_path, 4)
    lines, asked = _harvest(session, tmp_path, capsys, _porsche_result, "--limit", "-1")
    assert asked == []
    assert not [line for line in lines if line.endswith(" looked up")]
    assert "0 labelled, 0 unknown" in lines[-1]


def test_main_is_incremental_by_default(tmp_path: Path) -> None:
    """Resume support: a second run only queries newly-present plates,
    so we don't burn API budget re-labelling known cars on every soak."""
    session = _write_minimal_session(tmp_path)
    cfg_path = tmp_path / "dvsa.json"

    # First run labels both plates.
    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        dvsa_label.main([str(session), "--config", str(cfg_path)])

    # Second run: no new plates. The client must not be called.
    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.return_value = None  # would fail if called
        dvsa_label.main([str(session), "--config", str(cfg_path)])
        assert client.lookup_plate.call_count == 0


def test_main_re_label_flag_overwrites_existing(tmp_path: Path) -> None:
    """``--re-label`` forces re-query of every plate, including ones
    previously recorded as unknown (e.g. a private plate since put on
    a vehicle)."""
    session = _write_minimal_session(tmp_path)
    cfg_path = tmp_path / "dvsa.json"

    # First run: both plates land in "unknown".
    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.return_value = None
        dvsa_label.main([str(session), "--config", str(cfg_path)])
    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert payload["n_unknown"] == 2

    # Re-run with --re-label: both plates now resolve.
    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        dvsa_label.main([str(session), "--config", str(cfg_path), "--re-label"])

    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert payload["n_labelled"] == 2
    assert payload["n_unknown"] == 0


def test_main_limit_caps_distinct_plates_processed(tmp_path: Path) -> None:
    session = _write_minimal_session(tmp_path)
    cfg_path = tmp_path / "dvsa.json"

    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        dvsa_label.main([str(session), "--config", str(cfg_path), "--limit", "1"])
        assert client.lookup_plate.call_count == 1

    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert payload["n_labelled"] == 1


def test_main_records_skipped_non_canonical_in_output(tmp_path: Path) -> None:
    """End-to-end: a session with mixed canonical + garbage plates
    bills DVSA only for the real ones, persists the garbage list for
    operator inspection, and emits the new `n_skipped_non_canonical`
    summary field."""
    session = tmp_path / "session_demo"
    session.mkdir()
    (session / "session_demo_alpr_by_track.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {
                        "track_id": 1,
                        "best_preferred": {
                            "track_id": 1,
                            "snap_index": 1,
                            "image": "x.jpg",
                            "ocr_text": "AE13SJX",
                            "ocr_conf": 0.99,
                            "det_conf": 0.9,
                        },
                    },
                    {
                        "track_id": 2,
                        "best_preferred": {
                            "track_id": 2,
                            "snap_index": 1,
                            "image": "y.jpg",
                            "ocr_text": "123889",
                            "ocr_conf": 0.99,
                            "det_conf": 0.9,
                        },
                    },
                ]
            }
        )
    )
    cfg = tmp_path / "dvsa.json"
    cfg.write_text(
        json.dumps(
            {
                "x_api_key": "k",
                "oauth": {
                    "client_id": "cid",
                    "client_secret": "sec",
                    "token_url": "u",
                    "scope": "s",
                },
            }
        )
    )

    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        dvsa_label.main([str(session), "--config", str(cfg)])
        # Only the canonical plate should reach the client.
        assert client.lookup_plate.call_count == 1
        assert client.lookup_plate.call_args.args[0] == "AE13SJX"

    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert payload["n_skipped_non_canonical"] == 1
    assert payload["skipped_non_canonical"] == ["123889"]
    assert payload["n_labelled"] == 1
    assert "123889" not in payload["labels"]


def test_the_skipped_plates_add_up_over_the_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _write_session_with_plates(tmp_path, 2)
    rollup = session / "session_demo_alpr_by_track.json"
    plates = rollup.read_text()
    for garbage in ("E41571", "E41572"):
        rollup.write_text(plates.replace("AB11CDE", garbage))
        _harvest(session, tmp_path, capsys, _porsche_result)
    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert payload["skipped_non_canonical"] == ["E41571", "E41572"]
    assert payload["n_skipped_non_canonical"] == 2


def test_main_include_non_canonical_flag_queries_garbage(tmp_path: Path) -> None:
    """``--include-non-canonical`` recovers the pre-filter behaviour:
    every above-threshold plate gets a lookup attempt, none get skipped."""
    session = tmp_path / "session_demo"
    session.mkdir()
    (session / "session_demo_alpr_by_track.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {
                        "track_id": 1,
                        "best_preferred": {
                            "track_id": 1,
                            "snap_index": 1,
                            "image": "y.jpg",
                            "ocr_text": "123889",
                            "ocr_conf": 0.99,
                            "det_conf": 0.9,
                        },
                    },
                ]
            }
        )
    )
    cfg = tmp_path / "dvsa.json"
    cfg.write_text(
        json.dumps(
            {
                "x_api_key": "k",
                "oauth": {
                    "client_id": "cid",
                    "client_secret": "sec",
                    "token_url": "u",
                    "scope": "s",
                },
            }
        )
    )

    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.return_value = None  # plate genuinely not on register
        dvsa_label.main([str(session), "--config", str(cfg), "--include-non-canonical"])
        assert client.lookup_plate.call_count == 1

    payload = json.loads((session / "session_demo_dvsa_labels.json").read_text())
    assert payload["n_skipped_non_canonical"] == 0
    assert payload["n_unknown"] == 1
    assert payload["unknown"] == ["123889"]


# ----------------------------------------------------------------------
# Stationary-beacon suppression keeps a parked car's plate from being
# attributed (and DVSA-labelled) onto every track that drove past it.


def test_collect_plate_requests_parked_suppression() -> None:
    from streettracker.analysis.parked import ParkedDetection

    def _read(tid: int, snap: int, text: str, conf: float) -> dict:
        return {
            "track_id": tid,
            "snap_index": snap,
            "image": f"vehicle_{tid}_main_{snap}.jpg",
            "ocr_text": text,
            "ocr_conf": conf,
            "det_conf": 0.9,
        }

    def _track(tid: int, snap: int) -> dict:
        return {
            "track_id": tid,
            "best_preferred": _read(tid, snap, "LX19PXR", 0.99),
        }

    # Tracks 1 + 2 are passing cars anchored to a parked car's beacon
    # read; track 9 read the same plate away from the beacon (the parked
    # car's genuine departure).
    by_track = {"tracks": [_track(1, 1), _track(2, 1), _track(9, 5)]}
    detection = ParkedDetection(
        suppressed={(1, 1), (2, 1)},
        reads_by_track={
            1: [_read(1, 1, "LX19PXR", 0.99), _read(1, 2, "AB12CDE", 0.95)],
            2: [_read(2, 1, "LX19PXR", 0.99)],
            9: [_read(9, 5, "LX19PXR", 0.99)],
        },
    )

    requests_, skipped = dvsa_label._collect_plate_requests(
        by_track, 0.9, canonical_only=True, detection=detection
    )

    by_plate = {r.plate: r for r in requests_}
    assert by_plate["LX19PXR"].track_ids == [9]  # only the genuine read
    assert by_plate["AB12CDE"].track_ids == [1]  # re-anchored to own plate
    assert skipped == []
    all_tids = [t for r in requests_ for t in r.track_ids]
    assert 2 not in all_tids  # nothing genuine left -> dropped


def test_main_clears_track_ids_on_orphaned_labelled_plates(tmp_path: Path) -> None:
    """A previously-labelled plate with no anchored tracks left in the
    current rollup (e.g. a parked-beacon plate whose every read was
    suppressed) keeps its DVSA data but loses its stale track
    attributions -- otherwise the make/model corpus keeps cropping the
    old host tracks under the parked car's make."""
    session = _write_minimal_session(tmp_path)
    cfg_path = tmp_path / "dvsa.json"
    out_path = session / "session_demo_dvsa_labels.json"

    # Prior harvest: an orphaned plate (no longer in the rollup) carrying
    # stale host-track attributions, plus a plate still present.
    out_path.write_text(
        json.dumps(
            {
                "labels": {
                    "ZZ99ZZZ": {
                        "plate": "ZZ99ZZZ",
                        "plate_conf": 0.99,
                        "track_ids": [101, 102, 103],
                        "make": "DACIA",
                        "model": "DUSTER",
                        "year": 2019,
                    },
                    "AE13SJX": {
                        "plate": "AE13SJX",
                        "plate_conf": 0.99,
                        "track_ids": [55],
                        "make": "PORSCHE",
                        "model": "911",
                        "year": 2013,
                    },
                },
                "unknown": [],
                "skipped_non_canonical": [],
            }
        )
    )

    with patch("streettracker.cli.dvsa_label.DvsaClient") as cls:
        client = cls.return_value
        client.lookup_plate.side_effect = lambda plate: _porsche_result(plate)
        rc = dvsa_label.main([str(session), "--config", str(cfg_path)])

    assert rc == 0
    payload = json.loads(out_path.read_text())
    orphan = payload["labels"]["ZZ99ZZZ"]
    assert orphan["track_ids"] == []  # attributions scrubbed
    assert orphan["make"] == "DACIA"  # DVSA data retained
    # The still-present plate's track_ids reflect the current rollup.
    assert payload["labels"]["AE13SJX"]["track_ids"] == [1]


def test_collect_plate_requests_combined_gate() -> None:
    """The combined gate keeps a read at >= 0.8 that another snap agrees with
    or that >= 2 tracks share, and drops a lone read however confident."""
    from streettracker.analysis.alpr.gate import PlateGate

    def best(tid: int, plate: str, conf: float, n_agree: int) -> dict:
        return {
            "track_id": tid,
            "best_preferred": {
                "track_id": tid,
                "snap_index": 1,
                "image": f"vehicle_{tid}_main_1.jpg",
                "ocr_text": plate,
                "ocr_conf": conf,
                "n_agree": n_agree,
            },
        }

    by_track = {
        "tracks": [
            best(1, "AB12CDE", 0.85, 1),  # a snap agrees -> kept
            best(2, "LA68EWY", 0.99, 0),  # lone read, support 1 -> dropped
            best(3, "GL74JYW", 0.82, 0),  # 2 tracks read it -> kept
            best(4, "HN74AUC", 0.70, 5),  # below the confidence floor -> dropped
        ]
    }
    reqs, _ = dvsa_label._collect_plate_requests(
        by_track, PlateGate(mode="combined"), support={"LA68EWY": 1, "GL74JYW": 2}
    )
    assert [r.plate for r in reqs] == ["AB12CDE", "GL74JYW"]


# ----------------------------------------------------------------------
# A parked car's plate, read on the cars that pass it.


def _write_session_past_a_parked_car(tmp_path: Path, n_passing: int) -> Path:
    """``n_passing`` cars whose best read is the plate of one parked car
    (AB10CDE, always at the same place in the picture). The third car was read
    under its own plate too (AB13CDE), and one more car (AB16CDE) was read well
    away from the parked one."""
    session = _write_minimal_session(tmp_path)

    def read(tid: int, snap: int, text: str, conf: float, x: int) -> dict:
        return {
            "pipeline": "preferred",
            "track_id": tid,
            "snap_index": snap,
            "image": f"vehicle_{tid}_main_{snap}.jpg",
            "ocr_text": text,
            "ocr_conf": conf,
            "det_conf": 0.9,
            "det_bbox": [x, 440, x + 130, 474],
        }

    passing = list(range(1, n_passing + 1))
    reads = [read(tid, 1, "AB10CDE", 0.99, 2000 + tid) for tid in passing]
    reads.append(read(60, 1, "AB16CDE", 0.99, 500))
    tracks = [{"track_id": r["track_id"], "best_preferred": r} for r in reads]
    own = read(3, 2, "AB13CDE", 0.97, 900)
    (session / "session_demo_alpr_by_track.json").write_text(json.dumps({"tracks": tracks}))
    (session / "session_demo_alpr.json").write_text(json.dumps([*reads, own]))
    records = [
        {"track_id": tid, "class_name": "car", "speed_px_s": 60.0, "time_start_unix": 100.0 * tid}
        for tid in [*passing, 60]
    ]
    (session / "session_demo_data.json").write_text(json.dumps(records))
    return session


def test_a_parked_cars_plate_is_not_looked_up_for_the_cars_that_pass_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _write_session_past_a_parked_car(tmp_path, n_passing=5)
    lines, asked = _harvest(session, tmp_path, capsys, _porsche_result)
    assert lines[0] == (
        "[dvsa-label] parked-plate suppression: 1 beacon(s); 5 reads across "
        "5 passing tracks re-anchored or dropped"
    )
    assert asked == ["AB13CDE", "AB16CDE"]  # the third car's own plate, and the car elsewhere
    labels = json.loads((session / "session_demo_dvsa_labels.json").read_text())["labels"]
    assert {plate: row["track_ids"] for plate, row in labels.items()} == {
        "AB13CDE": [3],
        "AB16CDE": [60],
    }


@pytest.mark.parametrize(
    ("n_passing", "flags"),
    [(5, ["--no-parked-suppression"]), (3, [])],
    ids=["switched-off", "too-few-cars-to-tell"],
)
def test_without_a_parked_car_every_plate_is_looked_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], n_passing: int, flags: list[str]
) -> None:
    session = _write_session_past_a_parked_car(tmp_path, n_passing)
    lines, asked = _harvest(session, tmp_path, capsys, _porsche_result, *flags)
    assert not any("parked-plate" in line for line in lines)
    assert asked == ["AB10CDE", "AB16CDE"]


def test_a_low_plate_gate_still_finds_the_parked_car(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every read that may be looked up has to count as a sign of the parked
    car too, however low the gate, or its plate goes to the cars that pass."""
    session = _write_session_past_a_parked_car(tmp_path, n_passing=5)
    for name in ("alpr", "alpr_by_track"):
        path = session / f"session_demo_{name}.json"
        path.write_text(path.read_text().replace("0.99", "0.4"))
    _, asked = _harvest(session, tmp_path, capsys, _porsche_result, "--conf-threshold", "0.3")
    assert asked == ["AB13CDE", "AB16CDE"]


def test_the_file_grows_with_every_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each answer is paid for, so it is on disk before the next one is asked
    for. A run that is killed half-way loses nothing."""
    session = _write_session_with_plates(tmp_path, 4)
    out_path = session / "session_demo_dvsa_labels.json"
    on_disk: list[tuple[int, int]] = []

    def register(plate: str) -> MotLookupResult | None:
        if out_path.exists():
            payload = json.loads(out_path.read_text())
            on_disk.append((payload["n_labelled"], payload["n_unknown"]))
        return None if plate == "AB11CDE" else _porsche_result(plate)

    _harvest(session, tmp_path, capsys, register)
    assert on_disk == [(1, 0), (1, 1), (2, 1)]
    final = json.loads(out_path.read_text())
    assert (final["n_labelled"], final["n_unknown"], final["n_high_conf_plates"]) == (3, 1, 4)


def test_the_last_line_counts_the_file_and_this_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _write_session_with_plates(tmp_path, 4)
    out_path = session / "session_demo_dvsa_labels.json"

    def register(plate: str) -> MotLookupResult | None:
        if plate == "AB12CDE":
            raise RuntimeError("DVSA is down")
        return None if plate == "AB11CDE" else _porsche_result(plate)

    lines, asked = _harvest(session, tmp_path, capsys, register)
    assert lines[-1] == (
        f"[dvsa-label] wrote {out_path.resolve()}: 2 labelled, 1 unknown, 0 skipped "
        "(non-canonical), 1 api errors (2 new labels + 1 new unknown this run)"
    )
    # Only the lookup that failed is made again.
    lines, asked = _harvest(session, tmp_path, capsys, _porsche_result)
    assert asked == ["AB12CDE"]
    assert lines[-1].endswith("0 api errors (1 new labels + 0 new unknown this run)")
