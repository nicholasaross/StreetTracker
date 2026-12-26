"""Make/model inference: classifier, per-track voting, and the CLI.

Builds a tiny random-init checkpoint on the fly (no training, no hub
download) and runs the real classify + aggregate + CLI paths against a
synthetic session. torch / torchvision aren't on CI, so the module is
skipped there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from streettracker.analysis.makemodel.infer import (  # noqa: E402
    Candidate,
    MakeModelClassifier,
    aggregate_by_track,
    main,
)
from streettracker.analysis.makemodel.model import MakeModelNet, save_checkpoint  # noqa: E402

_UK_MAKES = ("AUDI", "BMW", "FORD")


def _checkpoint(tmp_path: Path, *, input_size: int = 512) -> Path:
    """What ``makemodel-train-uk`` writes: a ``make`` head, with the class
    names and the input size in the metadata."""
    net = MakeModelNet({"make": len(_UK_MAKES)}, pretrained=False)
    ckpt = tmp_path / "uk.pt"
    meta = {"kind": "uk_make", "input_size": input_size, "make_names": list(_UK_MAKES)}
    save_checkpoint(net, ckpt, metadata=meta)
    return ckpt


# ----------------------------------------------------------------------
# Classifier.


def test_classify_ranks_makes(tmp_path: Path) -> None:
    clf = MakeModelClassifier(_checkpoint(tmp_path), device="cpu", top_k=2)
    assert clf.input_size == 512  # picked up from checkpoint metadata
    cands = clf.classify(np.zeros((300, 400, 3), dtype=np.uint8), (50, 40, 200, 180))
    assert len(cands) == 2
    assert all(isinstance(c, Candidate) for c in cands)
    # Sorted high-to-low confidence.
    assert cands[0].conf >= cands[1].conf
    for c in cands:
        assert 0.0 <= c.conf <= 1.0
        assert c.make in _UK_MAKES
        assert c.model is None and c.year is None  # the network predicts the make alone


def test_classify_without_bbox_returns_empty(tmp_path: Path) -> None:
    clf = MakeModelClassifier(_checkpoint(tmp_path), device="cpu")
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    assert clf.classify(image, None) == []


def test_another_kind_of_checkpoint_is_refused(tmp_path: Path) -> None:
    """The colour head's, say, or the CompCars make + model net retired in
    2026-12, which kept its class names under ``labels``."""
    ckpt = tmp_path / "compcars.pt"
    labels = {"make_names": ["Audi", "BMW"], "model_names": ["Q5"], "make_of_model": [0]}
    net = MakeModelNet({"make": 2, "model": 1}, pretrained=False)
    save_checkpoint(net, ckpt, metadata={"labels": labels})
    with pytest.raises(ValueError, match="not a UK make model.*'make_names'"):
        MakeModelClassifier(ckpt, device="cpu")


def test_input_size_arg_overrides_checkpoint_metadata(tmp_path: Path) -> None:
    clf = MakeModelClassifier(_checkpoint(tmp_path, input_size=512), device="cpu", input_size=384)
    assert clf.input_size == 384


# ----------------------------------------------------------------------
# Per-track aggregation (pure; no model).


def test_aggregate_confidence_weighted_vote() -> None:
    rows = [
        {"track_id": 7, "top_k": [{"make": "Audi", "model": "Audi Q5", "year": None, "conf": 0.9}]},
        {"track_id": 7, "top_k": [{"make": "Audi", "model": "Audi Q5", "year": None, "conf": 0.8}]},
        {
            "track_id": 7,
            "top_k": [{"make": "BMW", "model": "BMW 3 Series", "year": None, "conf": 0.7}],
        },
    ]
    out = aggregate_by_track(rows, conf_threshold=0.4)
    assert len(out) == 1
    t = out[0]
    # Audi Q5 weight 1.7 beats BMW 0.7.
    assert (t["make"], t["model"]) == ("Audi", "Audi Q5")
    assert t["conf"] == 0.9  # best single read of the winning class
    assert t["n_high_conf_reads"] == 3
    assert t["n_reads"] == 3


def test_aggregate_nulls_make_model_below_threshold() -> None:
    rows = [
        {"track_id": 1, "top_k": [{"make": "Audi", "model": "Audi Q5", "year": None, "conf": 0.2}]},
    ]
    out = aggregate_by_track(rows, conf_threshold=0.4)
    assert out[0]["make"] is None
    assert out[0]["model"] is None
    assert out[0]["conf"] == 0.2  # kept for debugging
    assert out[0]["n_high_conf_reads"] == 0


def test_aggregate_skips_tracks_with_no_candidates() -> None:
    rows = [{"track_id": 9, "top_k": []}]
    assert aggregate_by_track(rows, conf_threshold=0.4) == []


# ----------------------------------------------------------------------
# CLI.


def _session(tmp_path: Path) -> Path:
    sess = tmp_path / "session_x"
    sess.mkdir()
    Image.new("RGB", (400, 300), (120, 120, 120)).save(sess / "vehicle_1_main_1.jpg")
    sess.joinpath("session_x_data.json").write_text(
        json.dumps([{"track_id": 1, "main_snaps": [1], "main_snap_bboxes": [[64, 36, 200, 180]]}])
    )
    sess.joinpath("session_x_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    return sess


def test_cli_main_writes_outputs(tmp_path: Path) -> None:
    ckpt = _checkpoint(tmp_path)
    sess = _session(tmp_path)
    rc = main([str(sess), "--model", str(ckpt), "--cpu"])
    assert rc == 0

    per_image = json.loads((sess / "session_x_makemodel.json").read_text())
    assert per_image[0]["track_id"] == 1
    assert per_image[0]["has_bbox"] is True
    assert len(per_image[0]["top_k"]) >= 1

    by_track = json.loads((sess / "session_x_makemodel_by_track.json").read_text())
    t = by_track["tracks"][0]
    assert t["track_id"] == 1
    assert t["model"] is None and t["year"] is None  # null whatever the confidence


def test_cli_main_missing_checkpoint_returns_1(tmp_path: Path) -> None:
    sess = tmp_path / "s"
    sess.mkdir()
    assert main([str(sess), "--model", str(tmp_path / "nope.pt")]) == 1


def test_cli_main_not_a_dir_returns_2(tmp_path: Path) -> None:
    assert main([str(tmp_path / "missing"), "--model", str(_checkpoint(tmp_path))]) == 2


# ----------------------------------------------------------------------
# Crop mode follows the checkpoint's training corpus (2026-09-24).


def _plate_trained_checkpoint(tmp_path: Path) -> Path:
    net = MakeModelNet({"make": len(_UK_MAKES)}, pretrained=False)
    ckpt = tmp_path / "uk_plate.pt"
    meta = {
        "kind": "uk_make",
        "input_size": 224,
        "make_names": list(_UK_MAKES),
        "crop_mode": "plate",
        "crop_pad_frac": 0.1,
    }
    save_checkpoint(net, ckpt, metadata=meta)
    return ckpt


def test_legacy_checkpoint_keeps_hint_crops(tmp_path: Path) -> None:
    clf = MakeModelClassifier(_checkpoint(tmp_path), device="cpu")
    assert (clf.crop_mode, clf.pad_frac) == ("hint", 0.25)
    rc = main([str(_session(tmp_path)), "--model", str(_checkpoint(tmp_path)), "--cpu"])
    assert rc == 0
    per_image = json.loads((tmp_path / "session_x" / "session_x_makemodel.json").read_text())
    assert per_image[0]["crop_source"] == "hint"


def test_plate_trained_checkpoint_infers_fullframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import streettracker.analysis.vehicle_locator as vl

    monkeypatch.setattr(
        vl,
        "yolo_vehicle_detector",
        lambda *a, **k: lambda image: [(200.0, 100.0, 320.0, 200.0, 0.9)],
    )
    ckpt = _plate_trained_checkpoint(tmp_path)
    clf = MakeModelClassifier(ckpt, device="cpu")
    assert (clf.crop_mode, clf.pad_frac) == ("fullframe", 0.1)

    sess = _session(tmp_path)
    read = {
        "track_id": 1,
        "snap_index": 1,
        "det_bbox": [250, 180, 280, 190],
        "ocr_text": "AB12CDE",
        "ocr_conf": 0.97,
        "canonical_uk_shape": True,
        "static_suspect": False,
    }
    sess.joinpath("session_x_alpr.json").write_text(json.dumps([read]))
    no_poly = str(tmp_path / "no_polygon.json")
    assert main([str(sess), "--model", str(ckpt), "--cpu", "--road-polygon", no_poly]) == 0
    per_image = json.loads((sess / "session_x_makemodel.json").read_text())
    assert per_image[0]["crop_source"] == "plate"
    assert per_image[0]["has_bbox"] is True
    assert (sess / "session_x_vehicle_boxes.json").exists()
    # --crop-mode hint overrides the checkpoint.
    assert main([str(sess), "--model", str(ckpt), "--cpu", "--crop-mode", "hint"]) == 0
    per_image = json.loads((sess / "session_x_makemodel.json").read_text())
    assert per_image[0]["crop_source"] == "hint"
