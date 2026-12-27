"""Tests for the corpus, production-model and training-run summaries."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from streettracker.control import training


def test_latest_corpus_reads_manifest(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    d = runs / "uk_crops_0614_512"
    d.mkdir(parents=True)
    samples = [
        {"path": "FORD/a.jpg", "make": "FORD", "car": "AB12CDE"},
        {"path": "FORD/b.jpg", "make": "FORD", "car": "AB12CDE"},
        {"path": "FORD/c.jpg", "make": "FORD", "car": "CD34EFG"},
        {"path": "BMW/d.jpg", "make": "BMW", "car": "EF56GHI"},
    ]
    (d / "manifest.json").write_text(json.dumps({"makes": ["BMW", "FORD"], "samples": samples}))
    corpus = training.latest_corpus(runs)
    assert corpus is not None
    assert corpus.name == "uk_crops_0614_512"
    assert corpus.n_crops == 4
    assert corpus.n_makes == 2
    assert corpus.n_cars == 3
    assert corpus.per_make_cars == {"BMW": 1, "FORD": 2}


def test_latest_corpus_none_when_empty(tmp_path: Path) -> None:
    assert training.latest_corpus(tmp_path / "nope") is None
    (tmp_path / "runs").mkdir()
    assert training.latest_corpus(tmp_path / "runs") is None


def test_model_info_prefers_sidecar(tmp_path: Path) -> None:
    model = tmp_path / "makemodel_b0.pt"
    model.write_bytes(b"not-a-real-checkpoint")
    sidecar = tmp_path / "makemodel_b0.meta.json"
    sidecar.write_text(
        json.dumps(
            {
                "arch": "efficientnet_b5",
                "input_size": 456,
                "n_makes": 36,
                "val_make_top1": 0.402,
                "promoted_at": "2026-06-14T10:00:00+01:00",
                "trained_corpus": {"n_cars": 1200, "n_makes": 36, "n_crops": 32777},
            }
        )
    )
    # allow_torch True but the sidecar means the bogus checkpoint is never read.
    info = training.model_info(model, allow_torch=True)
    assert info is not None
    assert info.source == "sidecar"
    assert info.arch == "efficientnet_b5"
    assert info.val_make_top1 == 0.402
    assert info.trained_corpus["n_cars"] == 1200


def test_model_info_unavailable_without_torch(tmp_path: Path) -> None:
    model = tmp_path / "makemodel_b0.pt"
    model.write_bytes(b"x")
    info = training.model_info(model, allow_torch=False)
    assert info is not None
    assert info.source == "unavailable"


def test_model_info_none_when_missing(tmp_path: Path) -> None:
    assert training.model_info(tmp_path / "absent.pt") is None


def test_training_runs_sorted(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name, acc in (("uk_make_0611_b5", 0.349), ("uk_make_0614_b5", 0.402)):
        d = runs / name
        d.mkdir(parents=True)
        (d / "history.json").write_text(
            json.dumps(
                {
                    "best_epoch": 16,
                    "best_val_make_top1": acc,
                    "makes": ["FORD", "BMW"],
                    "history": [{"epoch": 1}, {"epoch": 2}],
                }
            )
        )
    got = training.training_runs(runs)
    assert {r.name for r in got} == {"uk_make_0611_b5", "uk_make_0614_b5"}
    best = max(got, key=lambda r: r.best_val_make_top1 or 0)
    assert best.name == "uk_make_0614_b5"
    assert best.n_makes == 2
    assert best.n_epochs == 2


def test_training_runs_reads_crop_mode_and_compare_report(tmp_path: Path) -> None:
    d = tmp_path / "runs" / "uk_make_0924_b6"
    d.mkdir(parents=True)
    (d / "history.json").write_text(
        json.dumps(
            {
                "best_epoch": 3,
                "best_val_make_top1": 0.6,
                "makes": ["FORD"],
                "history": [{}],
                "crop_mode": "plate",
                "crop_pad_frac": 0.1,
            }
        )
    )
    [run] = training.training_runs(tmp_path / "runs")
    assert (run.crop_mode, run.crop_pad_frac, run.compare) == ("plate", 0.1, None)

    # A report landing later is picked up (the cache keys on it too).
    report = {
        "delta": {"candidate_minus_production": 0.05, "ci95": [0.02, 0.08]},
        "rows": [{"name": "production_clean_crops", "track_acc": 0.47}],
    }
    time.sleep(0.01)
    (d / "compare.json").write_text(json.dumps(report))
    [run] = training.training_runs(tmp_path / "runs")
    assert run.compare is not None
    assert run.compare["delta"]["candidate_minus_production"] == 0.05
    assert run.compare["production_clean_track_acc"] == 0.47


def test_legacy_history_defaults_to_hint(tmp_path: Path) -> None:
    d = tmp_path / "runs" / "uk_make_0707_b6"
    d.mkdir(parents=True)
    (d / "history.json").write_text(
        json.dumps({"best_epoch": 20, "best_val_make_top1": 0.451, "makes": [], "history": []})
    )
    [run] = training.training_runs(tmp_path / "runs")
    assert run.crop_mode == "hint"


def _write_corpus(runs: Path, name: str, cars: list[str]) -> Path:
    d = runs / name
    d.mkdir(parents=True)
    samples = [{"path": f"FORD/{c}.jpg", "make": "FORD", "car": c} for c in cars]
    (d / "manifest.json").write_text(json.dumps({"makes": ["FORD"], "samples": samples}))
    return d


def test_latest_corpus_skips_capped_ab_builds(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    full = _write_corpus(runs, "uk_crops_0929_576", ["A", "B", "C"])
    capped = _write_corpus(runs, "uk_crops_1001_576_cap30", ["A", "B"])
    os.utime(full, (1, 1))  # the capped build is the newest on disk
    assert capped.stat().st_mtime > full.stat().st_mtime
    corpus = training.latest_corpus(runs)
    assert corpus is not None and corpus.name == "uk_crops_0929_576"
    # Only capped corpora: fall back to them rather than reporting none.
    other = tmp_path / "runs2"
    _write_corpus(other, "uk_crops_1001_576_cap30", ["A"])
    corpus = training.latest_corpus(other)
    assert corpus is not None and corpus.name == "uk_crops_1001_576_cap30"
