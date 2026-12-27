"""makemodel-compare --eval-session: held-out cars from fresh sessions' DVSA
labels, minus every car a compared model trained on. Pure (no torch), so it
runs on CI; the end-to-end CLI test lives in test_compare.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from streettracker.analysis.makemodel.compare import (
    HeldOutCar,
    _production_corpus,
    excluded_cars,
    session_cars,
    target_label,
)


def _labels(output_root: Path, sess: str, labels: dict) -> None:
    d = output_root / sess
    d.mkdir(parents=True)
    (d / f"{sess}_dvsa_labels.json").write_text(json.dumps({"labels": labels}))


def _row(make: str, track_ids: list[int], **extra: str) -> dict:
    return {"make": make, "track_ids": track_ids, **extra}


def _cars(output_root: Path, *sessions: str, **asked: Any) -> list[HeldOutCar]:
    """``session_cars``, with every car and track unless ``asked`` says less."""
    every = {"exclude_cars": set(), "target": "make", "max_tracks_per_car": 0, "max_cars": 0}
    return session_cars(output_root, list(sessions), seed=0, **{**every, **asked})


def test_session_cars_skip_trained_and_unlabelled_cars(tmp_path: Path) -> None:
    _labels(
        tmp_path,
        "session_a",
        {
            "AB12CDE": _row("FORD", [1, 2]),
            "TRAINED1": _row("AUDI", [3]),  # in a training corpus: excluded
            "NOTRACK1": _row("KIA", []),  # cleared by the plate gate
            "NOMAKE1": _row("", [4]),
        },
    )
    cars = _cars(tmp_path, "session_a", exclude_cars={"TRAINED1"})
    assert [(c.car, c.label, c.tracks) for c in cars] == [
        ("AB12CDE", "FORD", [("session_a", 1), ("session_a", 2)])
    ]


def test_session_cars_merge_sessions_and_cap_tracks(tmp_path: Path) -> None:
    _labels(tmp_path, "session_a", {"AB12CDE": _row("FORD", [1, 2])})
    _labels(tmp_path, "session_b", {"AB12CDE": _row("FORD", [7, 8])})
    cars = _cars(tmp_path, "session_a", "session_b")
    assert cars[0].tracks == [
        ("session_a", 1),
        ("session_a", 2),
        ("session_b", 7),
        ("session_b", 8),
    ]
    capped = _cars(tmp_path, "session_a", "session_b", max_tracks_per_car=3)
    assert len(capped[0].tracks) == 3
    # Seeded: every model compared on these cars gets the same tracks.
    again = _cars(tmp_path, "session_a", "session_b", max_tracks_per_car=3)
    assert again[0].tracks == capped[0].tracks


def test_session_cars_label_each_target_like_the_corpus_builder(tmp_path: Path) -> None:
    _labels(
        tmp_path,
        "session_a",
        {"AB12CDE": _row("FORD", [1], model="FIESTA", primary_colour="Silver")},
    )
    row = {"make": "FORD", "model": "FIESTA", "primary_colour": "Silver"}
    for target in ("make", "colour", "body_type"):
        cars = _cars(tmp_path, "session_a", target=target)
        assert cars[0].label == target_label(row, target) != ""


@pytest.mark.parametrize("left", [None, b"", b'{"labels": {"AB1', b"\x00" * 64])
def test_session_cars_unreadable_labels_is_an_error(tmp_path: Path, left: bytes | None) -> None:
    (tmp_path / "session_a").mkdir()
    path = tmp_path / "session_a" / "session_a_dvsa_labels.json"
    if left is not None:
        path.write_bytes(left)
    with pytest.raises(ValueError, match="no readable DVSA labels") as exc:
        _cars(tmp_path, "session_a")
    # It names the file and says what is wrong with it.
    assert str(exc.value).startswith(f"{path}: no readable DVSA labels (")
    assert str(exc.value.__cause__) in str(exc.value)


@pytest.mark.parametrize("left", [None, b"", b'{"trained_corp', b"\x00" * 64, b"{}"])
def test_production_corpus_is_unknown_without_a_usable_sidecar(
    tmp_path: Path, left: bytes | None
) -> None:
    corpus = _corpus(tmp_path, "uk_crops_prod", ["PROD1"])
    sidecar = tmp_path / "makemodel_b0.meta.json"
    sidecar.write_text(json.dumps({"trained_corpus": {"name": corpus.name}}))
    assert _production_corpus(tmp_path / "makemodel_b0.pt", tmp_path) == corpus
    if left is None:
        sidecar.unlink()
    else:
        sidecar.write_bytes(left)
    assert _production_corpus(tmp_path / "makemodel_b0.pt", tmp_path) is None


def test_target_label_rejects_an_unknown_target() -> None:
    with pytest.raises(ValueError, match="target must be one of"):
        target_label({"make": "FORD"}, "wheels")


def _corpus(root: Path, name: str, cars: list[str]) -> Path:
    d = root / name
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"samples": [{"car": c} for c in cars]}))
    return d


def test_excluded_cars_per_mode(tmp_path: Path) -> None:
    cand = _corpus(tmp_path, "uk_crops_cand", ["CAND1", "SHARED"])
    prod = _corpus(tmp_path, "uk_crops_prod", ["PROD1", "SHARED"])
    # Val-split mode: production's cars only (the split handles the candidate's).
    assert excluded_cars(cand, [prod]) == {"PROD1", "SHARED"}
    # Fresh-car sessions: every car either model trained on.
    sess = ["session_a"]
    assert excluded_cars(cand, [prod], eval_sessions=sess) == {"PROD1", "SHARED", "CAND1"}
    # New passes of known cars: nothing dropped.
    assert excluded_cars(cand, [prod], eval_sessions=sess, include_trained_cars=True) == set()
    with pytest.raises(ValueError, match="needs eval_sessions"):
        excluded_cars(cand, [prod], include_trained_cars=True)
