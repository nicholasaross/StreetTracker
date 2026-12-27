"""UK make dataset: make normalization, by-car split, extraction.

torch/torchvision/cv2 aren't on CI, so this module is skipped there.
The by-car split is the load-bearing correctness property -- a car's
near-duplicate frames must never straddle train and val.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("cv2")

from streettracker.analysis.makemodel.dataset import build_eval_transform  # noqa: E402
from streettracker.analysis.makemodel.uk_dataset import (  # noqa: E402
    UKMakeDataset,
    _discover_labelled_sessions,
    _load_session_labels,
    build_main,
    extract_crops,
    normalize_make,
    train_main,
)
from streettracker.control.progress import make_parser  # noqa: E402


def test_normalize_make() -> None:
    assert normalize_make("ford") == "FORD"
    assert normalize_make("  Mercedes-Benz ") == "MERCEDES-BENZ"
    assert normalize_make("land  rover") == "LAND ROVER"
    assert normalize_make(None) == ""
    # Synonym fold: DVSA's short "MERCEDES" collapses onto "MERCEDES-BENZ"
    # so the marque isn't split across two classes.
    assert normalize_make("MERCEDES") == "MERCEDES-BENZ"
    assert normalize_make(" mercedes ") == "MERCEDES-BENZ"
    assert normalize_make("MERCEDES-BENZ") == "MERCEDES-BENZ"


def test_normalize_make_drops_dvsa_placeholders() -> None:
    """DVSA placeholder "makes" must not become training classes — the
    literal "UNKNOWN" trained as a real class in the 0707 corpus (5 cars
    crossed min_cars_per_make). Placeholders normalise to "" so
    extract_crops drops them like a missing make."""
    assert normalize_make("UNKNOWN") == ""
    assert normalize_make(" unknown ") == ""
    assert normalize_make("Not  Known") == ""
    assert normalize_make("NONE") == ""


def _write_dataset(root: Path) -> None:
    """Manifest with 2 makes x 2 cars; FORD car P1 has 2 crops. Each car
    also carries a body_type and a colour, so the same fixture drives the
    make, body-type and colour dataset paths (FORD -> hatchback / blue,
    AUDI -> saloon / black)."""
    root.mkdir(parents=True, exist_ok=True)
    samples = [
        ("FORD", "hatchback", "blue", "P1", 2),
        ("FORD", "hatchback", "blue", "P2", 1),
        ("AUDI", "saloon", "black", "P3", 2),
        ("AUDI", "saloon", "black", "P4", 1),
    ]
    manifest_samples = []
    for make, body, colour, car, n in samples:
        (root / make).mkdir(exist_ok=True)
        for i in range(n):
            rel = f"{make}/{car}_{i}.jpg"
            Image.new("RGB", (224, 224), (80, 80, 80)).save(root / rel)
            manifest_samples.append(
                {"path": rel, "make": make, "car": car, "body_type": body, "colour": colour}
            )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "makes": ["AUDI", "FORD"],
                "body_types": ["hatchback", "saloon"],
                "colours": ["black", "blue"],
                "samples": manifest_samples,
            }
        )
    )


def test_by_car_split_has_no_leakage(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    train = UKMakeDataset(tmp_path, "train", val_frac=0.5, seed=0)
    val = UKMakeDataset(tmp_path, "val", make_names=train.make_names, val_frac=0.5, seed=0)

    train_cars = {s.car for s in train._samples}
    val_cars = {s.car for s in val._samples}
    assert train_cars and val_cars
    assert train_cars.isdisjoint(val_cars)  # the core guarantee
    # All four crops + the P1 duplicate accounted for, none lost.
    assert len(train) + len(val) == 6
    assert train.make_names == val.make_names == ("AUDI", "FORD")


def test_dataset_yields_tensor_and_make_index(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    ds = UKMakeDataset(tmp_path, "train", transform=build_eval_transform(), val_frac=0.5)
    img, lab = ds[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 224, 224)
    assert lab["make"] in (0, 1)
    counts = ds.class_counts()
    assert set(counts) == {"make"}
    assert sum(counts["make"]) == len(ds)


def test_body_type_dataset_split(tmp_path: Path) -> None:
    """label_field='body_type' trains the coarse head: classes in canonical
    BODY_TYPES order, by-car split, no leakage, labels keyed 'body_type'."""
    _write_dataset(tmp_path)
    train = UKMakeDataset(tmp_path, "train", label_field="body_type", val_frac=0.5, seed=0)
    val = UKMakeDataset(
        tmp_path,
        "val",
        label_field="body_type",
        class_names=train.class_names,
        val_frac=0.5,
        seed=0,
    )
    assert train.class_names == ("hatchback", "saloon")  # canonical order, present-only
    assert {s.car for s in train._samples}.isdisjoint({s.car for s in val._samples})
    assert len(train) + len(val) == 6
    _img, lab = train[0]
    assert set(lab) == {"body_type"}
    assert set(train.class_counts()) == {"body_type"}


def test_colour_dataset_split(tmp_path: Path) -> None:
    """label_field='colour' trains the colour head: classes in canonical
    COLOUR_CLASSES order, by-car split, no leakage, labels keyed 'colour'."""
    _write_dataset(tmp_path)
    train = UKMakeDataset(tmp_path, "train", label_field="colour", val_frac=0.5, seed=0)
    val = UKMakeDataset(
        tmp_path,
        "val",
        label_field="colour",
        class_names=train.class_names,
        val_frac=0.5,
        seed=0,
    )
    assert train.class_names == ("black", "blue")  # canonical order, present-only
    assert {s.car for s in train._samples}.isdisjoint({s.car for s in val._samples})
    assert len(train) + len(val) == 6
    _img, lab = train[0]
    assert set(lab) == {"colour"}
    assert set(train.class_counts()) == {"colour"}


def test_body_type_dataset_drops_unlabelled(tmp_path: Path) -> None:
    """A car whose model wasn't covered (body_type == '') is excluded from
    the body-type dataset but would still count for make training."""
    root = tmp_path / "c"
    root.mkdir()
    (root / "FORD").mkdir()
    samples = []
    for car, body in (("P1", "hatchback"), ("P2", "hatchback"), ("P3", "")):
        rel = f"FORD/{car}.jpg"
        Image.new("RGB", (224, 224), (80, 80, 80)).save(root / rel)
        samples.append({"path": rel, "make": "FORD", "car": car, "body_type": body})
    (root / "manifest.json").write_text(
        json.dumps({"makes": ["FORD"], "body_types": ["hatchback"], "samples": samples})
    )
    train = UKMakeDataset(root, "train", label_field="body_type", val_frac=0.5, seed=0)
    val = UKMakeDataset(
        root,
        "val",
        label_field="body_type",
        class_names=train.class_names,
        val_frac=0.5,
        seed=0,
    )
    seen = {s.car for s in train._samples} | {s.car for s in val._samples}
    assert seen == {"P1", "P2"}  # P3 (empty body_type) dropped from both splits


def test_extract_crops_from_synthetic_session(tmp_path: Path) -> None:
    import cv2

    sess = tmp_path / "session_t"
    sess.mkdir()
    # Two snaps for track 1 (plate AB12CDE, a FORD).
    for n in (1, 2):
        cv2.imwrite(str(sess / f"vehicle_1_main_{n}.jpg"), np.full((300, 400, 3), 90, np.uint8))
    sess.joinpath("session_t_data.json").write_text(
        json.dumps(
            [
                {
                    "track_id": 1,
                    "main_snaps": [1, 2],
                    "main_snap_bboxes": [[60, 40, 200, 180], [60, 40, 200, 180]],
                }
            ]
        )
    )
    sess.joinpath("session_t_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    sess.joinpath("session_t_dvsa_labels.json").write_text(
        json.dumps(
            {
                "labels": {
                    "AB12CDE": {
                        "make": "Ford",
                        "model": "FOCUS",
                        "primary_colour": "Blue",
                        "track_ids": [1],
                    }
                }
            }
        )
    )

    out = tmp_path / "uk_crops"
    stats = extract_crops([sess], out, min_cars_per_make=1)
    assert stats["n_makes"] == 1
    assert stats["n_cars"] == 1
    assert stats["n_crops"] == 2  # both snaps cropped
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["makes"] == ["FORD"]
    assert len(manifest["samples"]) == 2
    # FOCUS -> hatchback body-type label is derived + carried through.
    assert manifest["body_types"] == ["hatchback"]
    assert all(s["body_type"] == "hatchback" for s in manifest["samples"])
    assert stats["n_cars_body_labelled"] == 1
    assert stats["body_car_counts"] == {"hatchback": 1}
    # DVSA "Blue" -> colour label is derived + carried through the same way.
    assert manifest["colours"] == ["blue"]
    assert all(s["colour"] == "blue" for s in manifest["samples"])
    assert stats["n_cars_colour_labelled"] == 1
    assert stats["colour_car_counts"] == {"blue": 1}
    assert all((out / s["path"]).exists() for s in manifest["samples"])


def test_extract_crops_cuts_each_crop_from_its_own_snap(tmp_path: Path) -> None:
    """The snaps are opened ahead of the cutting, and one can't be read."""
    import cv2

    sess = tmp_path / "session_t"
    sess.mkdir()
    grey = {(1, 1): 40, (1, 2): 80, (2, 1): 120, (2, 2): 160, (3, 1): 200, (3, 2): 240}
    for (track, n), level in grey.items():
        picture = np.full((300, 400, 3), level, np.uint8)
        cv2.imwrite(str(sess / f"vehicle_{track}_main_{n}.jpg"), picture)
    (sess / "vehicle_2_main_1.jpg").write_bytes(b"")
    hint = [60, 40, 200, 180]
    (sess / "session_t_data.json").write_text(
        json.dumps(
            [
                {"track_id": t, "main_snaps": [1, 2], "main_snap_bboxes": [hint, hint]}
                for t in (1, 2, 3)
            ]
        )
    )
    (sess / "session_t_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    plates = {1: "AB12CDE", 2: "CD34EFG", 3: "EF56GHJ"}
    (sess / "session_t_dvsa_labels.json").write_text(
        json.dumps(
            {"labels": {plate: {"make": "Ford", "track_ids": [t]} for t, plate in plates.items()}}
        )
    )

    out = tmp_path / "uk_crops"
    assert extract_crops([sess], out, min_cars_per_make=1)["n_crops"] == 5
    seen = {}
    for sample in json.loads((out / "manifest.json").read_text())["samples"]:
        _make_and_plate, _session, _label, track, n = Path(sample["path"]).stem.split("_")
        assert sample["car"] == plates[int(track)]
        with Image.open(out / sample["path"]) as im:
            seen[int(track), int(n)] = int(np.asarray(im.convert("L")).max())
    assert seen.keys() == grey.keys() - {(2, 1)}
    assert all(abs(level - grey[key]) < 5 for key, level in seen.items())


def test_extract_crops_drops_makes_below_threshold(tmp_path: Path) -> None:
    sess = tmp_path / "session_t"
    sess.mkdir()
    import cv2

    cv2.imwrite(str(sess / "vehicle_1_main_1.jpg"), np.full((300, 400, 3), 90, np.uint8))
    sess.joinpath("session_t_data.json").write_text(
        json.dumps([{"track_id": 1, "main_snaps": [1], "main_snap_bboxes": [[60, 40, 200, 180]]}])
    )
    sess.joinpath("session_t_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    sess.joinpath("session_t_dvsa_labels.json").write_text(
        json.dumps({"labels": {"AB12CDE": {"make": "Ford", "model": "X", "track_ids": [1]}}})
    )
    stats = extract_crops([sess], tmp_path / "out", min_cars_per_make=5)
    assert stats["n_makes"] == 0  # only 1 FORD car, below threshold 5


# ----------------------------------------------------------------------
# CLI entry points.


def test_build_main_cli(tmp_path: Path) -> None:
    import cv2

    sess = tmp_path / "session_t"
    sess.mkdir()
    cv2.imwrite(str(sess / "vehicle_1_main_1.jpg"), np.full((300, 400, 3), 90, np.uint8))
    sess.joinpath("session_t_data.json").write_text(
        json.dumps([{"track_id": 1, "main_snaps": [1], "main_snap_bboxes": [[60, 40, 200, 180]]}])
    )
    sess.joinpath("session_t_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    sess.joinpath("session_t_dvsa_labels.json").write_text(
        json.dumps({"labels": {"AB12CDE": {"make": "Ford", "model": "X", "track_ids": [1]}}})
    )
    out = tmp_path / "crops"
    rc = build_main([str(out), "--sessions", str(sess), "--min-cars-per-make", "1"])
    assert rc == 0
    assert (out / "manifest.json").exists()


def test_train_main_cli(tmp_path: Path) -> None:
    _write_dataset(tmp_path / "crops")
    out = tmp_path / "run"
    rc = train_main(
        [
            str(tmp_path / "crops"),
            "--out",
            str(out),
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--no-pretrained",
            "--cpu",
        ]
    )
    assert rc == 0
    assert (out / "best.pt").exists()


def test_train_main_missing_manifest(tmp_path: Path) -> None:
    assert train_main([str(tmp_path / "nope")]) == 1


def test_extract_select_top_by_area_keeps_largest(tmp_path: Path) -> None:
    """select_top_by_area=1 keeps only each car's largest-bbox snap."""
    import cv2

    sess = tmp_path / "session_t"
    sess.mkdir()
    for n in (1, 2):
        cv2.imwrite(str(sess / f"vehicle_1_main_{n}.jpg"), np.full((300, 400, 3), 90, np.uint8))
    # snap 1 = big bbox, snap 2 = small bbox (sub-stream coords).
    sess.joinpath("session_t_data.json").write_text(
        json.dumps(
            [
                {
                    "track_id": 1,
                    "main_snaps": [1, 2],
                    "main_snap_bboxes": [[40, 30, 300, 260], [40, 30, 100, 90]],
                }
            ]
        )
    )
    sess.joinpath("session_t_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    sess.joinpath("session_t_dvsa_labels.json").write_text(
        json.dumps({"labels": {"AB12CDE": {"make": "Ford", "model": "X", "track_ids": [1]}}})
    )
    stats = extract_crops([sess], tmp_path / "crops", min_cars_per_make=1, select_top_by_area=1)
    assert stats["n_crops"] == 1
    manifest = json.loads((tmp_path / "crops" / "manifest.json").read_text())
    # snap 1 (the larger bbox) survived, not snap 2.
    assert manifest["samples"][0]["path"].endswith("_1_1.jpg")
    assert manifest["max_per_car"] == 1  # the cap is recorded with the corpus


def test_extract_crops_output_size(tmp_path: Path) -> None:
    """output_size sets the square crop edge (the 384-detail lever)."""
    import cv2

    sess = tmp_path / "session_t"
    sess.mkdir()
    cv2.imwrite(str(sess / "vehicle_1_main_1.jpg"), np.full((300, 400, 3), 90, np.uint8))
    sess.joinpath("session_t_data.json").write_text(
        json.dumps([{"track_id": 1, "main_snaps": [1], "main_snap_bboxes": [[60, 40, 200, 180]]}])
    )
    sess.joinpath("session_t_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    sess.joinpath("session_t_dvsa_labels.json").write_text(
        json.dumps({"labels": {"AB12CDE": {"make": "Ford", "model": "X", "track_ids": [1]}}})
    )
    out = tmp_path / "crops"
    extract_crops([sess], out, min_cars_per_make=1, output_size=384)
    manifest = json.loads((out / "manifest.json").read_text())
    with Image.open(out / manifest["samples"][0]["path"]) as im:
        assert im.size == (384, 384)
    assert manifest["max_per_car"] is None  # uncapped build


def test_train_main_input_size_passthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--input-size reaches TrainConfig (the trainer's resolution knob)."""
    import streettracker.analysis.makemodel.uk_dataset as uk

    _write_dataset(tmp_path / "crops")
    seen: dict[str, int] = {}

    def _fake_train(
        dataset_dir: object, out_dir: object, config: object, *, target: str = "make"
    ) -> dict:
        seen["input_size"] = config.input_size  # type: ignore[attr-defined]
        return {}

    monkeypatch.setattr(uk, "train_uk_make", _fake_train)
    rc = train_main([str(tmp_path / "crops"), "--input-size", "384", "--cpu"])
    assert rc == 0
    assert seen["input_size"] == 384


def test_train_main_backbone_passthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--backbone reaches TrainConfig (the capacity knob for hi-res crops)."""
    import streettracker.analysis.makemodel.uk_dataset as uk

    _write_dataset(tmp_path / "crops")
    seen: dict[str, str] = {}

    def _fake_train(
        dataset_dir: object, out_dir: object, config: object, *, target: str = "make"
    ) -> dict:
        seen["backbone"] = config.backbone  # type: ignore[attr-defined]
        return {}

    monkeypatch.setattr(uk, "train_uk_make", _fake_train)
    rc = train_main([str(tmp_path / "crops"), "--backbone", "efficientnet_b4", "--cpu"])
    assert rc == 0
    assert seen["backbone"] == "efficientnet_b4"


def test_train_main_target_body_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--target body_type reaches train_uk_make when the corpus carries
    body-type labels (guards the manifest-key check: body_types, plural)."""
    import streettracker.analysis.makemodel.uk_dataset as uk

    _write_dataset(tmp_path / "crops")  # writes a "body_types" manifest key
    seen: dict[str, str] = {}

    def _fake_train(
        dataset_dir: object, out_dir: object, config: object, *, target: str = "make"
    ) -> dict:
        seen["target"] = target
        return {}

    monkeypatch.setattr(uk, "train_uk_make", _fake_train)
    rc = train_main([str(tmp_path / "crops"), "--target", "body_type", "--cpu"])
    assert rc == 0
    assert seen["target"] == "body_type"


def test_train_main_target_colour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--target colour reaches train_uk_make when the corpus carries colour
    labels (guards the manifest-key check: colours, plural)."""
    import streettracker.analysis.makemodel.uk_dataset as uk

    _write_dataset(tmp_path / "crops")  # writes a "colours" manifest key
    seen: dict[str, str] = {}

    def _fake_train(
        dataset_dir: object, out_dir: object, config: object, *, target: str = "make"
    ) -> dict:
        seen["target"] = target
        return {}

    monkeypatch.setattr(uk, "train_uk_make", _fake_train)
    rc = train_main([str(tmp_path / "crops"), "--target", "colour", "--cpu"])
    assert rc == 0
    assert seen["target"] == "colour"


def test_train_main_body_type_rejects_legacy_corpus(tmp_path: Path) -> None:
    """A corpus built before body-type labels (no body_types key) is
    refused for --target body_type rather than silently training nothing."""
    root = tmp_path / "crops"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"makes": ["FORD"], "samples": []}))
    assert train_main([str(root), "--target", "body_type", "--cpu"]) == 1


def test_train_main_colour_rejects_legacy_corpus(tmp_path: Path) -> None:
    """A corpus built before colour labels (no colours key) is refused for
    --target colour rather than silently training nothing."""
    root = tmp_path / "crops"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"makes": ["FORD"], "samples": []}))
    assert train_main([str(root), "--target", "colour", "--cpu"]) == 1


# ----------------------------------------------------------------------
# Plate-anchored crop mode (the default since 2026-09-24).


class _StubDetector:
    def __init__(self, boxes: list[tuple[float, float, float, float, float]]) -> None:
        self.boxes = boxes

    def __call__(self, image: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        return list(self.boxes)


def _plate_session(tmp_path: Path) -> Path:
    """Track 1 (AB12CDE, a FORD) with 2 snaps; only snap 1 read its plate.
    The stale hint sits on the left; the car has moved right."""
    import cv2

    sess = tmp_path / "session_t"
    sess.mkdir()
    for n in (1, 2):
        img = np.full((300, 400, 3), 90, np.uint8)
        img[100:200, 200:320] = 200  # the car, bright
        cv2.imwrite(str(sess / f"vehicle_1_main_{n}.jpg"), img)
    sess.joinpath("session_t_data.json").write_text(
        json.dumps(
            [
                {
                    "track_id": 1,
                    "main_snaps": [1, 2],
                    "main_snap_bboxes": [[60, 40, 200, 180], [60, 40, 200, 180]],
                }
            ]
        )
    )
    sess.joinpath("session_t_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    sess.joinpath("session_t_alpr.json").write_text(
        json.dumps(
            [
                {
                    "track_id": 1,
                    "snap_index": 1,
                    "det_bbox": [250, 180, 280, 190],
                    "ocr_text": "AB12CDE",
                    "ocr_conf": 0.97,
                    "canonical_uk_shape": True,
                    "static_suspect": False,
                }
            ]
        )
    )
    sess.joinpath("session_t_dvsa_labels.json").write_text(
        json.dumps({"labels": {"AB12CDE": {"make": "Ford", "model": "FOCUS", "track_ids": [1]}}})
    )
    return sess


def test_extract_crops_plate_mode_crops_the_labelled_car(tmp_path: Path) -> None:
    sess = _plate_session(tmp_path)
    out = tmp_path / "crops"
    stats = extract_crops(
        [sess],
        out,
        min_cars_per_make=1,
        pad_frac=0.0,
        crop_mode="plate",
        vehicle_detector=_StubDetector([(200.0, 100.0, 320.0, 200.0, 0.9)]),
    )
    # Snap 2 has no read of the car's plate -> skipped, not hint-cropped.
    assert stats["n_crops"] == 1
    assert stats["n_snaps_unanchored"] == 1
    assert stats["n_no_vehicle"] == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["crop_mode"] == "plate"
    assert manifest["pad_frac"] == 0.0
    assert manifest["samples"][0]["path"].endswith("_1_1.jpg")
    # The crop is the car box (all bright), not the stale hint (grey road).
    with Image.open(out / manifest["samples"][0]["path"]) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    assert arr[arr > 20].mean() > 180  # ignore the black letterbox bars
    # Vehicle boxes were cached for the inference commands to reuse.
    assert (sess / "session_t_vehicle_boxes.json").exists()


def test_extract_crops_plate_mode_skips_plate_outside_any_vehicle(tmp_path: Path) -> None:
    sess = _plate_session(tmp_path)
    stats = extract_crops(
        [sess],
        tmp_path / "crops",
        min_cars_per_make=1,
        crop_mode="plate",
        vehicle_detector=_StubDetector([(0.0, 0.0, 50.0, 50.0, 0.9)]),
    )
    assert stats["n_crops"] == 0
    assert stats["n_no_vehicle"] == 1


_PLATE_AT = (250, 180, 280, 190)
_CAR_AT = (200.0, 100.0, 320.0, 200.0, 0.9)


def _street(root: Path, name: str, cars: dict[int, dict]) -> Path:
    """A session with one picture per snap. Each car (by track ID) has its
    ``plate`` as it was read, and a ``size`` per snap: how large its plate and
    its box are, since the larger one is the closer car."""
    import cv2

    sess = root / name
    sess.mkdir(parents=True)
    records, reads = [], []
    x1, y1, x2, y2 = _PLATE_AT
    for track, car in cars.items():
        for n, size in enumerate(car["sizes"], 1):
            cv2.imwrite(
                str(sess / f"vehicle_{track}_main_{n}.jpg"), np.full((300, 400, 3), 90, np.uint8)
            )
            reads.append(
                {
                    "track_id": track,
                    "snap_index": n,
                    "det_bbox": [x1, y1, x2 + size, y2],
                    "ocr_text": car["plate"],
                    "ocr_conf": 0.97,
                }
            )
        numbers = list(range(1, len(car["sizes"]) + 1))
        hints = [[60, 40, 200 + size, 180] for size in car["sizes"]]
        records.append({"track_id": track, "main_snaps": numbers, "main_snap_bboxes": hints})
    (sess / f"{name}_data.json").write_text(json.dumps(records))
    (sess / f"{name}_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    (sess / f"{name}_alpr.json").write_text(json.dumps(reads))
    return sess


def _label(sess: Path, labels: dict[str, dict]) -> None:
    (sess / f"{sess.name}_dvsa_labels.json").write_text(json.dumps({"labels": labels}))


@pytest.mark.parametrize("mode", ["hint", "plate"])
def test_extract_crops_leaves_out_what_it_cannot_use(tmp_path: Path, mode: str) -> None:
    """A car without a label, a label without a make, a box beside the picture
    and a picture that can't be opened."""
    cars = {
        1: {"plate": "AB12CDE", "sizes": [0, 0, 0, 0]},
        2: {"plate": "CD34EFG", "sizes": [0]},
        3: {"plate": "EF56GHJ", "sizes": [0]},
    }
    sess = _street(tmp_path, "session_t", cars)
    _label(
        sess,
        {
            "AB12CDE": {"make": "Ford", "track_ids": [1]},
            "EF56GHJ": {"make": "UNKNOWN", "track_ids": [3]},
        },
    )
    records = json.loads((sess / "session_t_data.json").read_text())
    records[0]["main_snap_bboxes"][2] = [700, 40, 800, 180]
    (sess / "session_t_data.json").write_text(json.dumps(records))
    (sess / "vehicle_1_main_4.jpg").write_bytes(b"")

    stats = extract_crops(
        [sess],
        tmp_path / "crops",
        min_cars_per_make=1,
        crop_mode=mode,
        vehicle_detector=_StubDetector([_CAR_AT]),
    )
    # Only the hint says where to cut; in plate mode the third snap's car is
    # where its plate is.
    taken = {"hint": ["1", "2"], "plate": ["1", "2", "3"]}[mode]
    samples = json.loads((tmp_path / "crops" / "manifest.json").read_text())["samples"]
    assert [Path(s["path"]).stem.split("_")[-1] for s in samples] == taken
    assert {s["car"] for s in samples} == {"AB12CDE"}
    assert (stats["n_cars"], stats["n_crops"]) == (1, len(taken))
    assert (stats["n_snaps_unanchored"], stats["n_no_vehicle"]) == (0, 0)


@pytest.mark.parametrize("mode", ["hint", "plate"])
def test_extract_crops_manifest_and_counts(tmp_path: Path, mode: str) -> None:
    """Two sessions, one car in both, a make with too few cars, and a car whose
    colour and body type nobody knows. Each car's closest pictures come first,
    and only two of them are kept."""
    first = _street(
        tmp_path,
        "session_a",
        {
            1: {"plate": "AB12CDE", "sizes": [10, 30, 20]},
            2: {"plate": "CD34EFG", "sizes": [5]},
            3: {"plate": "EF56GHJ", "sizes": [40]},
        },
    )
    _label(
        first,
        {
            "AB12CDE": {
                "make": "Ford",
                "model": "FOCUS",
                "primary_colour": "Blue",
                "track_ids": [1],
            },
            "CD34EFG": {"make": "Ford", "model": "?", "track_ids": [2]},
            "EF56GHJ": {
                "make": "Porsche",
                "model": "911",
                "primary_colour": "Black",
                "track_ids": [3],
            },
        },
    )
    second = _street(tmp_path, "session_b", {7: {"plate": "AB12CDE", "sizes": [15, 25]}})
    _label(
        second,
        {
            "AB12CDE": {
                "make": "FORD",
                "model": "FOCUS",
                "primary_colour": "Blue",
                "track_ids": [7],
            }
        },
    )
    out = tmp_path / "crops"
    stats = extract_crops(
        [first, second],
        out,
        min_cars_per_make=2,
        max_per_car=2,
        pad_frac=0.1,
        crop_mode=mode,
        vehicle_detector=_StubDetector([_CAR_AT]),
    )

    def sample(name: str, car: str, body: str, colour: str) -> dict:
        path = f"FORD/{name}.jpg"
        return {"path": path, "make": "FORD", "car": car, "body_type": body, "colour": colour}

    assert json.loads((out / "manifest.json").read_text()) == {
        "makes": ["FORD"],
        "body_types": ["hatchback"],
        "colours": ["blue"],
        "min_cars_per_make": 2,
        "max_per_car": 2,
        "crop_mode": mode,
        "pad_frac": 0.1,
        "output_size": 224,
        "samples": [
            sample("AB12CDE_session_a_1_2", "AB12CDE", "hatchback", "blue"),
            sample("AB12CDE_session_b_7_2", "AB12CDE", "hatchback", "blue"),
            sample("CD34EFG_session_a_2_1", "CD34EFG", "", ""),
        ],
    }
    assert stats == {
        "n_makes": 1,
        "n_body_types": 1,
        "n_cars_body_labelled": 1,
        "body_car_counts": {"hatchback": 1},
        "n_colours": 1,
        "n_cars_colour_labelled": 1,
        "colour_car_counts": {"blue": 1},
        "n_cars": 2,
        "n_cars_cropped": 2,
        "n_crops": 3,
        "crop_mode": mode,
        "n_snaps_unanchored": 0,
        "n_no_vehicle": 0,
        "make_car_counts": {"FORD": 2},
    }
    assert sorted(p.name for p in out.iterdir()) == ["FORD", "manifest.json"]
    # In plate mode the boxes are kept for the classifiers, for each session.
    for sess in (first, second):
        kept = (sess / f"{sess.name}_vehicle_boxes.json").exists()
        assert kept is (mode == "plate")


def test_extract_crops_takes_a_cars_latest_label(tmp_path: Path) -> None:
    """The register can say something else later on: the car was resprayed."""
    sessions = []
    for name, colour in (("session_a", "Blue"), ("session_b", "Red")):
        sess = _street(tmp_path, name, {1: {"plate": "AB12CDE", "sizes": [0]}})
        _label(sess, {"AB12CDE": {"make": "Ford", "primary_colour": colour, "track_ids": [1]}})
        sessions.append(sess)
    extract_crops(sessions, tmp_path / "crops", min_cars_per_make=1)
    samples = json.loads((tmp_path / "crops" / "manifest.json").read_text())["samples"]
    assert [s["colour"] for s in samples] == ["red", "red"]


def test_extract_crops_rejects_unknown_crop_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="crop_mode"):
        extract_crops([], tmp_path / "c", crop_mode="fullframe")


def test_build_main_defaults_to_plate_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import streettracker.analysis.makemodel.uk_dataset as uk

    seen: dict[str, str] = {}
    real = uk.extract_crops

    def _spy(*args: object, **kwargs: object) -> dict:
        seen["crop_mode"] = kwargs["crop_mode"]  # type: ignore[assignment]
        kwargs["vehicle_detector"] = _StubDetector([(200.0, 100.0, 320.0, 200.0, 0.9)])
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(uk, "extract_crops", _spy)
    sess = _plate_session(tmp_path)
    rc = build_main([str(tmp_path / "crops"), "--sessions", str(sess), "--min-cars-per-make", "1"])
    assert rc == 0
    assert seen["crop_mode"] == "plate"


# ----------------------------------------------------------------------
# What the two commands print. The control panel reads these lines.


def test_build_output_drives_the_panels_progress_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plate-mode build (the default) with only the vehicle detector
    stubbed. The panel takes the session count, the ``N/total cropped`` count
    for its bar, and the corpus totals the retrain decision turns on."""
    import streettracker.analysis.makemodel.uk_dataset as uk

    real = uk.extract_crops

    def _with_stub_detector(*args: object, **kwargs: object) -> dict:
        kwargs["vehicle_detector"] = _StubDetector([(200.0, 100.0, 320.0, 200.0, 0.9)])
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(uk, "extract_crops", _with_stub_detector)
    sess = _plate_session(tmp_path)
    out = tmp_path / "crops"
    assert build_main([str(out), "--sessions", str(sess), "--min-cars-per-make", "1"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"[makemodel-build-uk] 1 session(s) -> {out} (crop mode plate)"
    assert "[makemodel-build-uk] 1/1 cropped" in lines

    parser = make_parser("makemodel-build-uk")
    phases = []
    for line in lines:
        parser.feed(line)
        if parser.progress.phase not in phases:
            phases.append(parser.progress.phase)
    parser.finish(0)
    done = parser.progress
    assert phases == ["extracting", "cropping", "done"]
    assert (done.current, done.total, done.frac) == (1, 1, 1.0)
    assert done.metrics == {"sessions": 1, "makes": 1, "cars": 1, "crops": 1}
    # The per-make, body-type and colour lines that follow leave the totals
    # as the job's summary.
    assert lines[-1].startswith("[makemodel-build-uk] colours: ")
    assert done.summary == "[makemodel-build-uk] 1 makes, 1 cars, 1 crops"


def test_train_output_drives_the_panels_training_view(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real run on CPU that stops early. The panel takes the run's facts
    from the first line, one row per epoch for the loss curve, the early stop,
    and the best score and checkpoint from the last line.

    The run is sure to stop early: with patience 1 it ends at the first epoch
    that does not beat the best score, and a score over at most five
    validation crops can rise at most six times."""
    _write_dataset(tmp_path / "crops")
    out = tmp_path / "run"
    argv = [str(tmp_path / "crops"), "--out", str(out), "--epochs", "12", "--patience", "1"]
    argv += ["--batch-size", "2", "--num-workers", "0", "--no-pretrained", "--cpu"]
    assert train_main(argv) == 0
    lines = capsys.readouterr().out.splitlines()

    parser = make_parser("makemodel-train-uk")
    parser.feed(lines[0])
    facts = dict(parser.progress.metrics)
    assert (facts["target"], facts["device"], facts["amp"]) == ("make", "cpu", False)
    assert (facts["makes"], facts["crop_mode"]) == (2, "hint")
    assert facts["train_crops"] + facts["val_crops"] == 6
    assert parser.progress.phase == "starting"

    for line in lines[1:]:
        parser.feed(line)
    parser.finish(0)
    done = parser.progress
    rows = done.metrics["epochs"]
    stopped = done.metrics["early_stopped_at"]
    assert 2 <= stopped < 12
    assert [row["epoch"] for row in rows] == list(range(1, stopped + 1))
    assert all(set(row) == {"epoch", "loss", "make1", "make5", "sec"} for row in rows)
    assert (done.current, done.total) == (stopped, 12)  # the bar ends where the run did
    best = max(rows, key=lambda row: row["make1"])
    assert done.metrics["best_make1"] == best["make1"]
    assert rows[done.metrics["best_epoch"] - 1]["make1"] == best["make1"]
    assert done.metrics["checkpoint"] == str(out / "best.pt")
    assert done.phase == "done"
    assert done.summary == lines[-1]


def test_trainer_records_corpus_crop_settings_in_checkpoint(tmp_path: Path) -> None:
    """The checkpoint carries the corpus crop mode + pad so inference can
    reproduce the training crop (vehicle_locator.resolve_crop_settings)."""
    from streettracker.analysis.makemodel.model import load_checkpoint

    crops = tmp_path / "crops"
    _write_dataset(crops)
    manifest = json.loads((crops / "manifest.json").read_text())
    manifest.update({"crop_mode": "plate", "pad_frac": 0.1})
    (crops / "manifest.json").write_text(json.dumps(manifest))
    out = tmp_path / "run"
    args = [str(crops), "--out", str(out), "--epochs", "1", "--batch-size", "2"]
    assert train_main([*args, "--num-workers", "0", "--no-pretrained", "--cpu"]) == 0
    _model, meta = load_checkpoint(out / "best.pt")
    assert meta["crop_mode"] == "plate"
    assert meta["crop_pad_frac"] == 0.1


def test_trainer_legacy_corpus_has_no_crop_metadata(tmp_path: Path) -> None:
    from streettracker.analysis.makemodel.model import load_checkpoint

    _write_dataset(tmp_path / "crops")  # no crop_mode / pad_frac keys
    out = tmp_path / "run"
    args = [str(tmp_path / "crops"), "--out", str(out), "--epochs", "1", "--batch-size", "2"]
    assert train_main([*args, "--num-workers", "0", "--no-pretrained", "--cpu"]) == 0
    _model, meta = load_checkpoint(out / "best.pt")
    assert "crop_mode" not in meta and "crop_pad_frac" not in meta


def _train_with_scores(
    crops: Path, out: Path, monkeypatch: pytest.MonkeyPatch, scores: list[float], **config: object
) -> tuple[dict, dict]:
    """Run the trainer with ``scores`` as its validation results. Returns its
    summary and what its first epoch was given."""
    import streettracker.analysis.makemodel.uk_dataset as uk
    from streettracker.analysis.makemodel.training import TrainConfig

    left, given = list(scores), {}

    def one_epoch(model, loader, optimizer, losses, device, scaler, *, amp):  # noqa: ANN001
        given.setdefault("frozen", not any(p.requires_grad for p in model.backbone.parameters()))
        given.setdefault("weight", losses["make"].weight)
        given.setdefault("batches", len(loader))
        given.setdefault("lr", optimizer.param_groups[0]["lr"])
        optimizer.step()
        return 0.5

    def score(model, loader, device, *, amp):  # noqa: ANN001
        return {"make": {1: left.pop(0), 5: 1.0}}

    monkeypatch.setattr(uk, "train_one_epoch", one_epoch)
    monkeypatch.setattr(uk, "evaluate", score)
    settings = {"batch_size": 2, "num_workers": 0, "pretrained": False, "force_cpu": True}
    summary = uk.train_uk_make(crops, out, TrainConfig(**{**settings, **config}))  # type: ignore[arg-type]
    return summary, given


def test_training_stops_after_two_epochs_without_a_better_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from streettracker.analysis.makemodel.model import load_checkpoint

    _write_dataset(tmp_path / "crops")
    summary, _given = _train_with_scores(
        tmp_path / "crops",
        tmp_path / "run",
        monkeypatch,
        [0.5, 0.4, 0.6, 0.6, 0.5, 0.9],  # an equal score is not a better one
        epochs=6,
        patience=2,
    )
    assert (summary["best_epoch"], summary["best_val_make_top1"]) == (3, 0.6)
    assert [row["val_make_top1"] for row in summary["history"]] == [0.5, 0.4, 0.6, 0.6, 0.5]
    _model, meta = load_checkpoint(tmp_path / "run" / "best.pt")
    assert (meta["epoch"], meta["val_make_top1"], meta["make_names"]) == (3, 0.6, ["AUDI", "FORD"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[-2] == "[makemodel-uk] early stop after 5 epochs"
    assert lines[-1].startswith("[makemodel-uk] done: best make@1=0.600 (epoch 3) -> ")
    assert json.loads((tmp_path / "run" / "history.json").read_text()) == summary
    assert list(summary) == [
        "best_epoch",
        "best_val_make_top1",
        "makes",
        "history",
        "corpus",
        "crop_mode",
        "crop_pad_frac",
        "seed",
    ]


def test_training_settings_reach_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_dataset(tmp_path / "crops")
    _summary, given = _train_with_scores(
        tmp_path / "crops", tmp_path / "a", monkeypatch, [0.5], epochs=1
    )
    assert given["frozen"] is False
    assert given["weight"].shape == (2,)  # one weight per make, the rarer make the higher
    assert given["lr"] == 1e-4
    _summary, given = _train_with_scores(
        tmp_path / "crops",
        tmp_path / "b",
        monkeypatch,
        [0.5],
        epochs=1,
        freeze_backbone=True,
        class_weighting=False,
    )
    assert given["frozen"] is True
    assert given["weight"] is None


@pytest.mark.parametrize("left", [None, b"", b'{"labels": {"AB1', b"\x00" * 64])
def test_a_session_with_damaged_labels_adds_no_cars(tmp_path: Path, left: bytes | None) -> None:
    path = tmp_path / f"{tmp_path.name}_dvsa_labels.json"
    path.write_text(json.dumps({"labels": {"AB12CDE": {"make": "FORD"}}}))
    assert _load_session_labels(tmp_path) == {"AB12CDE": {"make": "FORD"}}
    if left is None:
        path.unlink()
    else:
        path.write_bytes(left)
    assert _load_session_labels(tmp_path) == {}


def test_labels_are_found_in_a_renamed_session_folder(tmp_path: Path) -> None:
    (tmp_path / "session_old_dvsa_labels.json").write_text(json.dumps({"labels": {"AB12CDE": {}}}))
    assert _load_session_labels(tmp_path) == {"AB12CDE": {}}


def test_labelled_sessions_are_discovered_by_their_labels_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oldest first, a renamed folder included; a folder that isn't a session's
    or has no labels is left out."""
    monkeypatch.chdir(tmp_path)
    for folder, file in [
        ("session_b", "session_b_dvsa_labels.json"),
        ("session_a", "session_old_dvsa_labels.json"),
        ("session_c", "session_c_data.json"),
        ("backup", "backup_dvsa_labels.json"),
    ]:
        (tmp_path / "output" / folder).mkdir(parents=True)
        (tmp_path / "output" / folder / file).write_text("{}")
    (tmp_path / "output" / "session_notes.txt").write_text("not a session")
    assert _discover_labelled_sessions() == [Path("output/session_a"), Path("output/session_b")]
