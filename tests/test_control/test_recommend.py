"""Tests for the retrain / promote recommendations: logic only, no files."""

from __future__ import annotations

import pytest

from streettracker.control.recommend import (
    promote_candidate,
    promote_recommendation,
    retrain_recommendation,
)
from streettracker.control.training import CorpusInfo, ModelInfo, TrainingRunInfo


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
    run, why = promote_candidate(_prod(), [_plate_run()])
    assert run is None and "makemodel-compare" in why
    run, _why = promote_candidate(_prod(), [_plate_run(compare=_report(0.08, [0.05, 0.11]))])
    assert run is not None and run.name == "uk_make_0924_b6"
