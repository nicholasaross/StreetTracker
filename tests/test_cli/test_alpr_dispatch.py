"""Lightweight tests for the ALPR CLI wrappers.

These avoid pulling in torch / the plate models by exercising:
- the top-level dispatcher's routing into each ALPR subcommand
- snap discovery, and the per-track rollup helpers in ``cli.alpr_run``
"""

from __future__ import annotations

from pathlib import Path

from streettracker.analysis.snap_assets import discover_vehicle_snaps
from streettracker.cli import alpr_run


def test_top_level_help_lists_alpr_commands() -> None:
    from streettracker.cli import _HELP

    assert "alpr-run" in _HELP
    assert "alpr-rescore" in _HELP
    assert "alpr-colour" in _HELP


def test_alpr_run_help_returns_zero(capsys) -> None:  # noqa: ANN001 — pytest fixture
    import pytest

    with pytest.raises(SystemExit) as exc:
        alpr_run.main(["--help"])
    assert exc.value.code == 0


# -------------------------- alpr_run helpers


def test_discover_snaps_filters_to_vehicle(tmp_path: Path) -> None:
    # Mixed vehicle + person + non-main files
    (tmp_path / "vehicle_1_main_1.jpg").write_bytes(b"")
    (tmp_path / "vehicle_1_main_2.jpg").write_bytes(b"")
    (tmp_path / "vehicle_2_main_1.jpg").write_bytes(b"")
    (tmp_path / "person_99_main_1.jpg").write_bytes(b"")
    (tmp_path / "vehicle_1_hq.jpg").write_bytes(b"")
    (tmp_path / "vehicle_1.jpg").write_bytes(b"")

    snaps = discover_vehicle_snaps(tmp_path)
    names = [p.name for (p, *_rest) in snaps]
    # Vehicle main snaps only, sorted
    assert names == [
        "vehicle_1_main_1.jpg",
        "vehicle_1_main_2.jpg",
        "vehicle_2_main_1.jpg",
    ]
    # Parsed track_id / snap_index are passed through correctly
    by_name = {p.name: (tid, n) for (p, tid, n, _cls) in snaps}
    assert by_name["vehicle_1_main_2.jpg"] == (1, 2)


def test_rollup_by_track_picks_the_highest_confidence() -> None:
    records = [
        {
            "pipeline": "preferred",
            "track_id": 1,
            "snap_index": 1,
            "image": "a.jpg",
            "ocr_text": "ABC",
            "ocr_conf": 0.3,
            "det_conf": 0.9,
            "canonical_uk_shape": False,
        },
        {
            "pipeline": "preferred",
            "track_id": 1,
            "snap_index": 2,
            "image": "b.jpg",
            "ocr_text": "AB12CDE",
            "ocr_conf": 0.95,
            "det_conf": 0.8,
            "ocr_char_probs": [0.99, 0.98, 0.95, 0.99, 0.99, 0.97, 0.99],
            "canonical_uk_shape": True,
        },
        # As confident, but later: the first one stands.
        {
            "pipeline": "preferred",
            "track_id": 1,
            "snap_index": 3,
            "image": "c.jpg",
            "ocr_text": "AB12CDF",
            "ocr_conf": 0.95,
            "det_conf": 0.95,
            "canonical_uk_shape": True,
        },
        # The surest of all, but by the plate reader that was removed.
        {
            "pipeline": "other",
            "track_id": 1,
            "snap_index": 4,
            "image": "d.jpg",
            "ocr_text": "AB12CDE",
            "ocr_conf": 0.99,
            "det_conf": 0.95,
            "canonical_uk_shape": True,
        },
        # Records with no OCR are skipped entirely
        {
            "pipeline": "preferred",
            "track_id": 2,
            "snap_index": 1,
            "image": "e.jpg",
            "ocr_text": None,
            "ocr_conf": None,
            "det_conf": None,
            "canonical_uk_shape": None,
        },
    ]
    # Track 2 had no OCR at all, so it does not appear.
    (track,) = alpr_run._rollup_by_track(records)["tracks"]
    assert track["track_id"] == 1
    assert list(track["best_preferred"].items()) == [
        ("track_id", 1),
        ("snap_index", 2),
        ("image", "b.jpg"),
        ("ocr_text", "AB12CDE"),
        ("ocr_conf", 0.95),
        # Per-character probabilities ride along for auditing the confidence.
        ("ocr_char_probs", [0.99, 0.98, 0.95, 0.99, 0.99, 0.97, 0.99]),
        ("det_conf", 0.8),
        # Downstream consumers (vehicles.py, dvsa-label) read the shape
        # without re-running the regex.
        ("canonical_uk_shape", True),
        ("n_agree", 0),
    ]


def test_first_snap_size_skips_an_empty_snap(tmp_path: Path) -> None:
    """A 0-byte snap (written as the device lost power) is skipped, not fatal."""
    from PIL import Image

    empty = tmp_path / "vehicle_1_main_1.jpg"
    empty.write_bytes(b"")
    good = tmp_path / "vehicle_1_main_2.jpg"
    Image.new("RGB", (64, 48)).save(good)
    snaps = [(empty, 1, 1, "vehicle"), (good, 1, 2, "vehicle")]
    assert alpr_run._first_snap_size(snaps) == (64, 48)
    assert alpr_run._is_empty(str(empty))
    assert not alpr_run._is_empty(str(good))
    assert not alpr_run._is_empty(None)


def test_cli_turns_off_ultralytics_autoinstall(monkeypatch) -> None:  # noqa: ANN001
    """No package installs into the venv mid-job unless explicitly allowed."""
    import os

    from streettracker.cli import main as cli_main

    monkeypatch.delenv("YOLO_AUTOINSTALL", raising=False)
    cli_main(["--version"])
    assert os.environ["YOLO_AUTOINSTALL"] == "false"
    monkeypatch.setenv("YOLO_AUTOINSTALL", "true")
    cli_main(["--version"])
    assert os.environ["YOLO_AUTOINSTALL"] == "true"  # an explicit opt-in wins
