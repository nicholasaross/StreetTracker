"""Tests for local introspection: session inventory, corpus + model stats,
training-run summaries, and the retrain / promote recommendations."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from streettracker.control import introspect
from streettracker.control.introspect import (
    CorpusInfo,
    ModelInfo,
    TrainingRunInfo,
    promote_recommendation,
    retrain_recommendation,
)

SESSION = "session_20260526_120000"
_JPEG = b"\xff\xd8\xff\xe0FAKE\xff\xd9"


def _make_session(root: Path, label: str = SESSION, *, n_snaps: int = 3) -> Path:
    d = root / label
    d.mkdir(parents=True)
    records = [
        {"track_id": 1, "class_name": "car", "time_start_unix": 1000.0, "time_end_unix": 1006.0},
        {"track_id": 2, "class_name": "car", "time_start_unix": 1010.0, "time_end_unix": 1020.0},
        {"track_id": 3, "class_name": "person", "time_start_unix": 1005.0, "time_end_unix": 1008.0},
    ]
    (d / f"{label}_data.json").write_text(json.dumps(records))
    (d / f"{label}_meta.json").write_text(
        json.dumps({"session_label": label, "session_start_unix": 990.0, "frame_size": [896, 512]})
    )
    for i in range(1, n_snaps + 1):
        (d / f"vehicle_{i}_main_1.jpg").write_bytes(_JPEG)
    # person crops must NOT be counted as snaps.
    (d / "person_9_main_1.jpg").write_bytes(_JPEG)
    return d


def test_session_info_counts_and_span(tmp_path: Path) -> None:
    d = _make_session(tmp_path, n_snaps=4)
    info = introspect.session_info(d)
    assert info.label == SESSION
    assert info.n_tracks == 3
    assert info.n_cars == 2
    assert info.n_persons == 1
    assert info.n_vehicle_snaps == 4  # vehicle main snaps
    assert info.n_person_snaps == 1  # the one person_9_main_1.jpg _make_session writes
    assert info.start_unix == 990.0  # meta wins over first track
    assert info.end_unix == 1020.0
    assert info.duration_s == 30.0
    assert info.finalised is True
    # No enrichment files written yet.
    assert info.has_alpr is False
    assert info.alpr_crop_mode is None
    assert info.alpr_ocr_conf is None
    assert info.n_dvsa_labels == 0
    assert info.has_vehicles is False
    assert info.has_makemodel is False
    assert info.has_colour is False
    assert info.has_people is False


@pytest.mark.parametrize(
    ("processed", "dropped", "share", "slow"),
    [
        (9_200, 800, 0.08, True),  # what the free clocks of 2026-06..12 cost
        (9_700, 300, 0.03, True),
        (9_900, 100, 0.01, False),
        (10_000, 0, 0.0, False),
        (10_000, None, None, False),  # recorded before frames were counted
        (0, 0, None, False),
    ],
)
def test_session_info_slow_session(
    tmp_path: Path, processed: int, dropped: int | None, share: float | None, slow: bool
) -> None:
    d = _make_session(tmp_path)
    meta = {"session_label": SESSION, "session_start_unix": 990.0, "frames_processed": processed}
    if dropped is not None:
        meta["frames_dropped"] = dropped
    (d / f"{SESSION}_meta.json").write_text(json.dumps(meta))
    info = introspect.session_info(d)
    assert info.missed_share == (None if share is None else pytest.approx(share))
    assert info.slow is slow
    assert info.start_unix == 990.0


def test_session_info_without_a_meta_file(tmp_path: Path) -> None:
    """A pull of the session still being recorded has no _meta.json."""
    d = _make_session(tmp_path)
    (d / f"{SESSION}_meta.json").unlink()
    info = introspect.session_info(d)
    assert (info.missed_share, info.slow) == (None, False)
    assert info.start_unix == 1000.0  # the first track's


def test_session_info_alpr_crop_mode_stamp(tmp_path: Path) -> None:
    d = _make_session(tmp_path)
    (d / f"{SESSION}_alpr_by_track.json").write_text("{}")
    # Sidecar without a stamp (pre-2026-07-28 static-filter run):
    # provenance unknown -> treated as needing a fullframe re-run.
    sidecar = d / f"{SESSION}_static_plates.json"
    sidecar.write_text(json.dumps({"spots": [], "n_suspect_reads": 0}))
    assert introspect.session_info(d).alpr_crop_mode is None
    # Stamped sidecar (current alpr-run) -> mode surfaces. Bump the
    # mtime explicitly so the by-mtime cache can't serve the first read.
    sidecar.write_text(
        json.dumps(
            {
                "generated_at": "2026-07-28T09:00:00+00:00",
                "crop_mode": "fullframe",
                "spots": [],
                "n_suspect_reads": 0,
            }
        )
    )
    stat = sidecar.stat()
    os.utime(sidecar, (stat.st_atime + 10, stat.st_mtime + 10))
    assert introspect.session_info(d).alpr_crop_mode == "fullframe"
    # Fullframe but pre-2026-09-28: the reads carry the old always-~1.0
    # confidence, so the panel flags the session for alpr-rescore.
    assert introspect.session_info(d).alpr_ocr_conf is None


def test_session_info_alpr_ocr_conf_stamp(tmp_path: Path) -> None:
    d = _make_session(tmp_path)
    (d / f"{SESSION}_alpr_by_track.json").write_text("{}")
    (d / f"{SESSION}_static_plates.json").write_text(
        json.dumps({"crop_mode": "fullframe", "ocr_conf": "min_char", "spots": []})
    )
    info = introspect.session_info(d)
    assert (info.alpr_crop_mode, info.alpr_ocr_conf) == ("fullframe", "min_char")


def test_session_info_enrichment_badges(tmp_path: Path) -> None:
    d = _make_session(tmp_path)
    (d / f"{SESSION}_alpr_by_track.json").write_text("{}")
    (d / f"{SESSION}_dvsa_labels.json").write_text(
        json.dumps({"labels": {"AB12CDE": {}, "XY34ZZZ": {}}})
    )
    (d / f"{SESSION}_vehicles.json").write_text("[]")
    (d / f"{SESSION}_makemodel_by_track.json").write_text("{}")
    (d / f"{SESSION}_colour_by_track.json").write_text('{"tracks": []}')
    (d / f"{SESSION}_people.json").write_text("{}")
    info = introspect.session_info(d)
    assert info.has_alpr is True
    assert info.n_dvsa_labels == 2
    assert info.has_vehicles is True
    assert info.has_makemodel is True
    assert info.has_colour is True
    assert info.has_people is True


def test_session_info_events_fallback(tmp_path: Path) -> None:
    """With no data.json, counts come from events.jsonl (torn last line tolerated)."""
    label = "session_20260101_000000"
    d = tmp_path / label
    d.mkdir(parents=True)
    lines = [
        json.dumps(
            {"track_id": 1, "class_name": "car", "time_start_unix": 1.0, "time_end_unix": 2.0}
        ),
        json.dumps(
            {"track_id": 2, "class_name": "person", "time_start_unix": 3.0, "time_end_unix": 4.0}
        ),
        '{"track_id": 3, "class_name": "car"',  # torn tail
    ]
    (d / f"{label}_events.jsonl").write_text("\n".join(lines) + "\n")
    info = introspect.session_info(d)
    assert info.n_tracks == 2
    assert info.n_cars == 1
    assert info.finalised is False  # the picker won't offer it to enrich


def test_discover_and_list_sessions_newest_first(tmp_path: Path) -> None:
    _make_session(tmp_path, "session_20260101_000000")
    _make_session(tmp_path, "session_20260201_000000")
    sessions = introspect.list_local_sessions(tmp_path)
    assert [s.label for s in sessions] == [
        "session_20260201_000000",
        "session_20260101_000000",
    ]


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
    corpus = introspect.latest_corpus(runs)
    assert corpus is not None
    assert corpus.name == "uk_crops_0614_512"
    assert corpus.n_crops == 4
    assert corpus.n_makes == 2
    assert corpus.n_cars == 3
    assert corpus.per_make_cars == {"BMW": 1, "FORD": 2}


def test_latest_corpus_none_when_empty(tmp_path: Path) -> None:
    assert introspect.latest_corpus(tmp_path / "nope") is None
    (tmp_path / "runs").mkdir()
    assert introspect.latest_corpus(tmp_path / "runs") is None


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
    info = introspect.model_info(model, allow_torch=True)
    assert info is not None
    assert info.source == "sidecar"
    assert info.arch == "efficientnet_b5"
    assert info.val_make_top1 == 0.402
    assert info.trained_corpus["n_cars"] == 1200


def test_model_info_unavailable_without_torch(tmp_path: Path) -> None:
    model = tmp_path / "makemodel_b0.pt"
    model.write_bytes(b"x")
    info = introspect.model_info(model, allow_torch=False)
    assert info is not None
    assert info.source == "unavailable"


def test_model_info_none_when_missing(tmp_path: Path) -> None:
    assert introspect.model_info(tmp_path / "absent.pt") is None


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
    got = introspect.training_runs(runs)
    assert {r.name for r in got} == {"uk_make_0611_b5", "uk_make_0614_b5"}
    best = max(got, key=lambda r: r.best_val_make_top1 or 0)
    assert best.name == "uk_make_0614_b5"
    assert best.n_makes == 2
    assert best.n_epochs == 2


# ---- recommendations (logic-only, no fixtures) ----


def _model(acc: float | None, trained: dict | None) -> ModelInfo:
    return ModelInfo(
        path="m.pt", mtime=0.0, source="sidecar", val_make_top1=acc, trained_corpus=trained
    )


def _corpus(cars: int, makes: int, crops: int) -> CorpusInfo:
    return CorpusInfo(name="c", path="c", mtime=0.0, n_crops=crops, n_makes=makes, n_cars=cars)


def test_retrain_unknown_without_baseline() -> None:
    rec = retrain_recommendation(_corpus(1500, 36, 40000), _model(0.4, None))
    assert rec.verdict == "unknown"
    rec2 = retrain_recommendation(None, _model(0.4, {"n_cars": 1}))
    assert rec2.verdict == "unknown"


def test_retrain_recommend_on_growth() -> None:
    trained = {"n_cars": 1000, "n_makes": 33, "n_crops": 30000}
    rec = retrain_recommendation(_corpus(1500, 36, 40000), _model(0.4, trained))
    assert rec.verdict == "recommend"
    assert rec.evidence["deltas"]["cars"] == 500


def test_retrain_hold_below_threshold() -> None:
    trained = {"n_cars": 1000, "n_makes": 36, "n_crops": 30000}
    rec = retrain_recommendation(_corpus(1010, 36, 30100), _model(0.4, trained))
    assert rec.verdict == "hold"


def test_promote_recommend_when_candidate_wins() -> None:
    runs = [TrainingRunInfo("uk_make_0614_b5", "p", 1.0, 16, 0.402, 36, 30)]
    rec = promote_recommendation(_model(0.349, None), runs)
    assert rec.verdict == "recommend"
    assert rec.evidence["candidate"]["name"] == "uk_make_0614_b5"


def test_promote_hold_when_no_gain() -> None:
    runs = [TrainingRunInfo("uk_make_0614_b5", "p", 1.0, 16, 0.351, 36, 30)]
    rec = promote_recommendation(_model(0.349, None), runs)
    assert rec.verdict == "hold"


def test_promote_unknown_without_runs_or_prod_acc() -> None:
    assert promote_recommendation(_model(0.3, None), []).verdict == "unknown"
    runs = [TrainingRunInfo("uk_make_x", "p", 1.0, 1, 0.4, 36, 10)]
    assert promote_recommendation(_model(None, None), runs).verdict == "unknown"


# ---- crop-mode guard + head-to-head (2026-09-24) ----


def _prod(*, crop_mode: str | None = None, size: int = 100, mtime: float = 10.0) -> ModelInfo:
    return ModelInfo(
        path="m.pt",
        mtime=mtime,
        source="sidecar",
        val_make_top1=0.451,
        crop_mode=crop_mode,
        size=size,
    )


def _report(delta: float, ci: list[float], *, size: int = 100, mtime: float = 10.0) -> dict:
    return {
        "production": {"size": size, "mtime": mtime},
        "n_cars": 800,
        "n_tracks": 1900,
        "delta": {"candidate_minus_production": delta, "ci95": ci},
        "candidate_track_acc": 0.5,
        "production_track_acc": 0.5 - delta,
    }


def _plate_run(*, mtime: float = 20.0, compare: dict | None = None) -> TrainingRunInfo:
    return TrainingRunInfo(
        "uk_make_0924_b6", "p", mtime, 18, 0.62, 58, 20, crop_mode="plate", compare=compare
    )


def test_promote_unknown_for_new_cross_mode_run_without_head_to_head() -> None:
    """A plate-trained run's val make@1 (0.62 here) must NOT be compared with
    production's hint-crop 0.451 -- the verdict asks for the head-to-head."""
    rec = promote_recommendation(_prod(), [_plate_run()])
    assert rec.verdict == "unknown"
    assert rec.evidence["needs"] == "makemodel-compare"
    assert "not comparable" in rec.reason or "aren't comparable" in rec.reason


def test_promote_recommends_on_clear_head_to_head_win() -> None:
    rec = promote_recommendation(_prod(), [_plate_run(compare=_report(0.08, [0.05, 0.11]))])
    assert rec.verdict == "recommend"
    assert rec.evidence["candidate"]["name"] == "uk_make_0924_b6"
    assert "+8.0 pp" in rec.reason


def test_promote_holds_when_head_to_head_ci_crosses_zero() -> None:
    rec = promote_recommendation(_prod(), [_plate_run(compare=_report(0.02, [-0.01, 0.05]))])
    assert rec.verdict == "hold"


def test_stale_head_to_head_is_ignored() -> None:
    """A report made against a model that has since been replaced (different
    checkpoint size) doesn't count -- back to 'run the head-to-head'."""
    run = _plate_run(compare=_report(0.08, [0.05, 0.11], size=999))
    rec = promote_recommendation(_prod(), [run])
    assert rec.verdict == "unknown"


def test_old_cross_mode_runs_dont_block_legacy_comparison() -> None:
    """After a plate model is promoted, older hint runs (trained before it
    was installed) are history, not candidates needing a head-to-head."""
    old_hint = TrainingRunInfo("uk_make_0707_b6", "p", 5.0, 20, 0.451, 45, 20)
    new_plate = TrainingRunInfo("uk_make_1001_b6", "p", 30.0, 18, 0.60, 58, 20, crop_mode="plate")
    rec = promote_recommendation(_prod(crop_mode="plate", mtime=10.0), [new_plate, old_hint])
    assert rec.verdict in ("recommend", "hold")  # the legacy val comparison
    assert rec.evidence["candidate"]["name"] == "uk_make_1001_b6"


def _run(name: str, acc: float | None, mode: str = "hint", mtime: float = 1.0) -> TrainingRunInfo:
    return TrainingRunInfo(name, "p", mtime, 18, acc, 36, 20, crop_mode=mode)


@pytest.mark.parametrize(
    ("model", "runs", "verdict", "reason", "evidence"),
    [
        (_prod(), [_run("a", None)], "unknown", "No scored training runs under runs/.", {}),
        (
            _prod(crop_mode="plate"),
            [_run("a", 0.9)],
            "unknown",
            "No training run shares production's crop mode.",
            {},
        ),
        (
            _model(None, None),
            [_run("a", 0.3), _run("b", 0.4)],
            "unknown",
            "Best candidate b scores make@1 0.400, but the production model's accuracy is unknown "
            "(no sidecar) — can't compare.",
            {
                "candidate": {"name": "b", "val_make_top1": 0.4, "n_makes": 36},
                "production": None,
            },
        ),
        (
            _prod(),
            [_run("a", 0.456), _run("b", 0.4)],
            "recommend",
            "a make@1 0.456 beats production 0.451 (+0.005 ≥ 0.005).",
            {
                "candidate": {"name": "a", "val_make_top1": 0.456, "n_makes": 36},
                "production": {"val_make_top1": 0.451},
                "delta": 0.005,
                "margin": 0.005,
            },
        ),
        (
            _prod(),
            [_run("a", 0.4559)],
            "hold",
            "Best candidate a (0.456) does not beat production 0.451 by ≥ 0.005.",
            {
                "candidate": {"name": "a", "val_make_top1": 0.4559, "n_makes": 36},
                "production": {"val_make_top1": 0.451},
                "delta": 0.0049,
                "margin": 0.005,
            },
        ),
        (
            _prod(),
            [_run("new", 0.62, "plate", 20.0), _run("a", 0.46)],
            "unknown",
            "new was trained on plate-anchored crops but production on hint crops, so their val "
            "make@1 scores aren't comparable (different crops, val cars and makes). Run the "
            "head-to-head (makemodel-compare) before promoting.",
            {
                "candidate": {"name": "new", "val_make_top1": 0.62, "crop_mode": "plate"},
                "production": {"crop_mode": "hint"},
                "needs": "makemodel-compare",
            },
        ),
    ],
)
def test_the_promote_card_in_full(
    model: ModelInfo, runs: list[TrainingRunInfo], verdict: str, reason: str, evidence: dict
) -> None:
    rec = promote_recommendation(model, runs)
    assert rec.to_json_dict() == {
        "kind": "promote",
        "verdict": verdict,
        "reason": reason,
        "evidence": evidence,
    }


def test_the_best_head_to_head_decides_the_promote_card() -> None:
    better, worse = _report(0.08, [0.05, 0.11]), _report(0.02, [-0.01, 0.05])
    runs = [_plate_run(compare=worse), _run("won", 0.1), _run("a", 0.99)]
    runs[1].compare = better
    rec = promote_recommendation(_prod(), runs)
    assert rec.to_json_dict() == {
        "kind": "promote",
        "verdict": "recommend",
        "reason": "won vs production on 800 held-out cars (1900 tracks): per-track make@1 "
        "50.0% vs 42.0% (+8.0 pp, 95% CI +5.0..+11.0) — a clear win.",
        "evidence": {
            "candidate": {"name": "won", "crop_mode": "hint"},
            "head_to_head": better,
            "margin": 0.005,
        },
    }
    # No interval in the report (an old one): no recommendation on its word.
    del better["delta"]["ci95"], better["candidate_track_acc"]
    rec = promote_recommendation(_prod(), runs)
    assert (rec.verdict, rec.reason) == (
        "hold",
        "won vs production on 800 held-out cars (1900 tracks): per-track make@1 "
        "? vs 42.0% (+8.0 pp, 95% CI ?..?) — not a clear win over production.",
    )


def test_promote_candidate_refuses_incomparable_run() -> None:
    run, why = introspect.promote_candidate(_prod(), [_plate_run()])
    assert run is None and "makemodel-compare" in why
    run, _why = introspect.promote_candidate(
        _prod(), [_plate_run(compare=_report(0.08, [0.05, 0.11]))]
    )
    assert run is not None and run.name == "uk_make_0924_b6"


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
    [run] = introspect.training_runs(tmp_path / "runs")
    assert (run.crop_mode, run.crop_pad_frac, run.compare) == ("plate", 0.1, None)

    # A report landing later is picked up (the cache keys on it too).
    report = _report(0.05, [0.02, 0.08])
    report["rows"] = [{"name": "production_clean_crops", "track_acc": 0.47}]
    time.sleep(0.01)
    (d / "compare.json").write_text(json.dumps(report))
    [run] = introspect.training_runs(tmp_path / "runs")
    assert run.compare is not None
    assert run.compare["delta"]["candidate_minus_production"] == 0.05
    assert run.compare["production_clean_track_acc"] == 0.47


def test_legacy_history_defaults_to_hint(tmp_path: Path) -> None:
    d = tmp_path / "runs" / "uk_make_0707_b6"
    d.mkdir(parents=True)
    (d / "history.json").write_text(
        json.dumps({"best_epoch": 20, "best_val_make_top1": 0.451, "makes": [], "history": []})
    )
    [run] = introspect.training_runs(tmp_path / "runs")
    assert run.crop_mode == "hint"


def test_local_snapshot_composes(tmp_path: Path) -> None:
    out = tmp_path / "output"
    _make_session(out)
    snap = introspect.local_snapshot(out, tmp_path / "runs", tmp_path / "absent.pt")
    assert snap["totals"]["n_sessions"] == 1
    assert snap["totals"]["n_cars"] == 2
    assert snap["corpus"] is None
    assert snap["model"] is None
    assert snap["recommendations"]["retrain"]["kind"] == "retrain"
    assert snap["recommendations"]["promote"]["kind"] == "promote"


# ----------------------------------------------------------------------
# On-disk read cache.
#
# The cache was per-process, so every panel restart re-globbed every session
# directory and re-parsed every data.json -- O(files under output/), which by
# 2026-07-20 was 400k files across 30 sessions, and paid exactly when the
# panel is restarted after a big pull.


@pytest.fixture(autouse=True)
def _isolate_cache():
    """Each test starts from a clean, non-persisting cache."""
    introspect._CACHE.clear()
    introspect._CACHE_PATH = None
    introspect._CACHE_DIRTY = False
    yield
    introspect._CACHE.clear()
    introspect._CACHE_PATH = None
    introspect._CACHE_DIRTY = False


def test_cache_survives_a_restart(tmp_path):
    """The whole point: a second process must not redo the first's work."""
    f = tmp_path / "data.json"
    f.write_text('{"x": 1}', encoding="utf-8")

    calls = []

    def loader():
        calls.append(1)
        return {"parsed": True}

    introspect.load_cache(tmp_path)
    assert introspect._by_mtime(f, "t", loader) == {"parsed": True}
    assert introspect.save_cache() == 1

    # Simulate a restart: fresh in-process cache, same output root.
    introspect._CACHE.clear()
    assert introspect.load_cache(tmp_path) == 1
    assert introspect._by_mtime(f, "t", loader) == {"parsed": True}
    assert len(calls) == 1  # loader NOT called again


def test_a_changed_file_misses_the_persisted_cache(tmp_path):
    """Staleness must be impossible: mtime is part of the key."""
    f = tmp_path / "data.json"
    f.write_text("1", encoding="utf-8")
    introspect.load_cache(tmp_path)
    introspect._by_mtime(f, "t", lambda: "first")
    introspect.save_cache()

    introspect._CACHE.clear()
    introspect.load_cache(tmp_path)
    os.utime(f, (time.time() + 10, time.time() + 10))
    assert introspect._by_mtime(f, "t", lambda: "second") == "second"


def test_save_drops_entries_whose_file_moved_on(tmp_path):
    """Otherwise a re-pulled or deleted session accretes dead keys forever."""
    keep = tmp_path / "keep.json"
    gone = tmp_path / "gone.json"
    keep.write_text("1", encoding="utf-8")
    gone.write_text("1", encoding="utf-8")

    introspect.load_cache(tmp_path)
    introspect._by_mtime(keep, "t", lambda: 1)
    introspect._by_mtime(gone, "t", lambda: 2)
    gone.unlink()

    introspect._CACHE_DIRTY = True
    assert introspect.save_cache() == 1


def test_unserialisable_values_are_skipped_not_fatal(tmp_path):
    """A few loaders return dataclasses; they stay in-process rather than
    breaking the save for everything else."""

    class NotJson:
        pass

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text("1", encoding="utf-8")
    b.write_text("1", encoding="utf-8")

    introspect.load_cache(tmp_path)
    introspect._by_mtime(a, "t", lambda: {"fine": 1})
    introspect._by_mtime(b, "t", NotJson)
    assert introspect.save_cache() == 1  # only the JSON-able one


def test_cache_is_in_process_only_until_a_root_is_set(tmp_path):
    """Library callers and tests get no file written."""
    f = tmp_path / "x.json"
    f.write_text("1", encoding="utf-8")
    introspect._by_mtime(f, "t", lambda: 1)
    assert introspect.save_cache() == 0
    assert not (tmp_path / introspect._CACHE_FILE).exists()


def test_corrupt_cache_file_is_ignored(tmp_path):
    (tmp_path / introspect._CACHE_FILE).write_text("{not json", encoding="utf-8")
    assert introspect.load_cache(tmp_path) == 0


def test_save_is_a_noop_when_nothing_changed(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("1", encoding="utf-8")
    introspect.load_cache(tmp_path)
    introspect._by_mtime(f, "t", lambda: 1)
    assert introspect.save_cache() == 1
    assert introspect.save_cache() == 0  # dirty flag cleared


def _write_corpus(runs: Path, name: str, cars: list[str]) -> Path:
    d = runs / name
    d.mkdir(parents=True)
    samples = [{"path": f"FORD/{c}.jpg", "make": "FORD", "car": c} for c in cars]
    (d / "manifest.json").write_text(json.dumps({"makes": ["FORD"], "samples": samples}))
    return d


def test_latest_corpus_skips_capped_ab_builds(tmp_path: Path) -> None:
    import os

    runs = tmp_path / "runs"
    full = _write_corpus(runs, "uk_crops_0929_576", ["A", "B", "C"])
    capped = _write_corpus(runs, "uk_crops_1001_576_cap30", ["A", "B"])
    os.utime(full, (1, 1))  # the capped build is the newest on disk
    assert capped.stat().st_mtime > full.stat().st_mtime
    corpus = introspect.latest_corpus(runs)
    assert corpus is not None and corpus.name == "uk_crops_0929_576"
    # Only capped corpora: fall back to them rather than reporting none.
    other = tmp_path / "runs2"
    _write_corpus(other, "uk_crops_1001_576_cap30", ["A"])
    corpus = introspect.latest_corpus(other)
    assert corpus is not None and corpus.name == "uk_crops_1001_576_cap30"


def test_snapshot_names_production_run_and_its_corpus(tmp_path: Path) -> None:
    import os

    runs = tmp_path / "runs"
    trained = _write_corpus(runs, "uk_crops_0929_576", ["A", "B", "C"])
    _write_corpus(runs, "uk_crops_1002_576", ["A", "B", "C", "D"])  # newer, not trained on
    os.utime(trained, (1, 1))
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


# ---- the stationary-vehicle guard's stamp ----


def test_guard_stamp_is_read_from_the_head_of_a_track_file(tmp_path: Path) -> None:
    rule = {"same_box_iou": 0.9, "min_tracks": 3}
    tracks = [{"track_id": i, "colour": "red", "conf": 0.9} for i in range(2000)]
    path = tmp_path / "s_colour_by_track.json"
    # Written as the classifier commands write it: the stamp first.
    path.write_text(json.dumps({"stationary_guard": rule, "tracks": tracks}, indent=2))
    assert path.stat().st_size > 4096 * 10
    assert introspect.guard_stamp(path) == rule


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"tracks": [{"track_id": 1}]}, indent=2),  # made before the guard
        "{",  # torn
        "",
    ],
    ids=["no stamp", "torn", "empty"],
)
def test_a_track_file_without_a_stamp_has_none(tmp_path: Path, content: str) -> None:
    path = tmp_path / "s_colour_by_track.json"
    path.write_text(content)
    assert introspect.guard_stamp(path) is None


def test_a_missing_track_file_has_no_stamp(tmp_path: Path) -> None:
    assert introspect.guard_stamp(tmp_path / "nope.json") is None
