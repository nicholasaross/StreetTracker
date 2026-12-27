"""Tests for the snapshot of what this PC holds."""

from __future__ import annotations

import json
import os
from pathlib import Path

from streettracker.control import introspect


def test_local_snapshot_composes(tmp_path: Path) -> None:
    out, label = tmp_path / "output", "session_20260526_120000"
    folder = out / label
    folder.mkdir(parents=True)
    tracks = [{"track_id": i, "class_name": c} for i, c in enumerate(["car", "car", "person"])]
    (folder / f"{label}_data.json").write_text(json.dumps(tracks))
    for name in ("vehicle_0_main_1.jpg", "vehicle_0_main_2.jpg", "person_2_main_1.jpg"):
        (folder / name).write_bytes(b"x")
    snap = introspect.local_snapshot(out, tmp_path / "runs", tmp_path / "absent.pt")
    assert [s["label"] for s in snap["sessions"]] == [label]
    assert snap["totals"] == {
        "n_sessions": 1,
        "n_tracks": 3,
        "n_cars": 2,
        "n_persons": 1,
        "n_vehicle_snaps": 2,
        "n_person_snaps": 1,
        "n_enriched": 0,
    }
    assert snap["corpus"] is None
    assert snap["model"] is None
    assert snap["recommendations"]["retrain"]["kind"] == "retrain"
    assert snap["recommendations"]["promote"]["kind"] == "promote"


def test_snapshot_names_production_run_and_its_corpus(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    # The second is newer, and the model was not trained on it.
    for name, cars in (("uk_crops_0929_576", "ABC"), ("uk_crops_1002_576", "ABCD")):
        (runs / name).mkdir(parents=True)
        samples = [{"path": f"FORD/{c}.jpg", "make": "FORD", "car": c} for c in cars]
        manifest = {"makes": ["FORD"], "samples": samples}
        (runs / name / "manifest.json").write_text(json.dumps(manifest))
    os.utime(runs / "uk_crops_0929_576", (1, 1))
    model = tmp_path / "makemodel_b0.pt"
    model.write_bytes(b"x")
    model.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "arch": "efficientnet_b6",
                "source_run": "uk_make_0929_b6",
                "trained_corpus": {"name": "uk_crops_0929_576", "n_cars": 3},
            }
        )
    )
    snap = introspect.local_snapshot(tmp_path / "output", runs, model, allow_torch=False)
    assert snap["model"]["source_run"] == "uk_make_0929_b6"
    assert snap["model_corpus"]["name"] == "uk_crops_0929_576"
    assert snap["corpus"]["name"] == "uk_crops_1002_576"  # newest, for the retrain check
