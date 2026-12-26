"""Coverage for ``streettracker.cli.batch``.

Mirrors ``test_cli/test_run.py`` -- the batch CLI is the file-source
counterpart of ``run``. The runtime itself is exercised in
``test_device/test_runtime.py``; here we only cover argument parsing,
error paths, the disable-snapshotter / disable-dashboard wiring
into ``run_session``, and one whole run over a small video file.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from streettracker.cli.batch import build_parser, main
from streettracker.sources.file import FileSource

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_CONFIG = REPO_ROOT / "configs" / "camera.example.json"


# ----------------------------------------------------------------------
# Argparse spec.


def test_parser_requires_config_and_video(tmp_path: Path) -> None:
    parser = build_parser()
    # No args at all -- argparse exits via SystemExit on missing positionals.
    try:
        parser.parse_args([])
    except SystemExit as exc:
        assert exc.code != 0
        return
    raise AssertionError("parser did not exit on missing video / --config")


def test_parser_accepts_full_arg_set(tmp_path: Path) -> None:
    parser = build_parser()
    cfg = tmp_path / "c.json"
    cfg.write_text("{}", encoding="utf-8")
    video = tmp_path / "clip.mp4"
    args = parser.parse_args(
        [
            str(video),
            "--config",
            str(cfg),
            "--codec",
            "h265",
            "--assumed-fps",
            "25",
            "--duration",
            "60",
            "--output-dir",
            str(tmp_path / "out"),
            "--no-html",
            "--no-json",
        ]
    )
    assert args.video == video
    assert args.config == cfg
    assert args.codec == "h265"
    assert args.assumed_fps == 25.0
    assert args.duration == 60.0
    assert args.no_html is True
    assert args.no_json is True


def test_parser_codec_choices_restricted(tmp_path: Path) -> None:
    parser = build_parser()
    cfg = tmp_path / "c.json"
    cfg.write_text("{}", encoding="utf-8")
    try:
        parser.parse_args([str(tmp_path / "v.mp4"), "--config", str(cfg), "--codec", "av1"])
    except SystemExit as exc:
        assert exc.code != 0
        return
    raise AssertionError("parser accepted an unknown codec")


# ----------------------------------------------------------------------
# main() failure paths.


def test_main_returns_2_when_video_missing(tmp_path: Path) -> None:
    cfg = tmp_path / "c.json"
    cfg.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    rc = main([str(tmp_path / "missing.mp4"), "--config", str(cfg)])
    assert rc == 2


def test_main_returns_2_when_config_missing(tmp_path: Path) -> None:
    # Touch the video so its existence check passes -- we want the
    # *config* error to be the one that surfaces.
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    rc = main([str(video), "--config", str(tmp_path / "absent.json")])
    assert rc == 2


def test_main_returns_2_on_unparseable_config(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a streettracker config"}', encoding="utf-8")
    rc = main([str(video), "--config", str(bad)])
    assert rc == 2


def test_main_returns_2_when_engine_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Same hardening as cli/run: batch must surface engine-not-found
    at startup via the shared validate_paths() rather than crashing
    deep inside Ultralytics during inference setup."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    cfg = tmp_path / "c.json"
    cfg.write_text(EXAMPLE_CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    # No yolov8m.engine on disk -> validate_paths should fail.
    rc = main([str(video), "--config", str(cfg)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "engine_path" in err


# ----------------------------------------------------------------------
# A whole run.


def test_every_frame_of_the_file_is_processed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file is read faster than the tracker runs, as on a real clip. Until
    2026-12 the frames it couldn't keep up with were thrown away."""
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    if not writer.isOpened():
        pytest.skip("cv2.VideoWriter could not open mp4v encoder")
    for i in range(30):
        writer.write(np.full((64, 64, 3), (0, i * 8, 255), dtype=np.uint8))
    writer.release()
    source = FileSource(video)
    source.open()
    in_file = sum(1 for _ in source.frames())
    source.close()
    assert in_file >= 25  # mp4v encoders sometimes lose 1-2 trailing frames

    class _SlowTracker:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None: ...

        def track(self, _frame: np.ndarray) -> list[Any]:
            time.sleep(0.01)
            return []

    monkeypatch.setattr(
        "streettracker.inference.ultralytics_runner.UltralyticsTracker", _SlowTracker
    )
    config = json.loads(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
    engine = tmp_path / "yolov8m.engine"
    engine.touch()
    config["inference"]["engine_path"] = str(engine)
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(config), encoding="utf-8")

    rc = main([str(video), "--config", str(cfg), "--output-dir", str(tmp_path / "out")])

    assert rc == 0
    [meta_path] = (tmp_path / "out").glob("*/*_meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert (meta["frames_processed"], meta["frames_dropped"]) == (in_file, 0)
    assert meta["frame_times"]["infer"]["n"] == in_file - 1  # not the one that loads the model


# ----------------------------------------------------------------------
# Top-level CLI dispatch routes 'batch'.


def test_cli_root_dispatches_batch_help() -> None:
    """`streettracker batch --help` should print help via the
    top-level dispatcher (smoke check that __init__.py wiring is live)."""
    from streettracker.cli import main as cli_main

    try:
        cli_main(["batch", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
        return
    raise AssertionError("--help did not raise SystemExit")
