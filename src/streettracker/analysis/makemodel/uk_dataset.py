"""StreetTracker-native make dataset, auto-labelled by DVSA plate lookups.

A classifier trained on a foreign dataset (CompCars) scored about 1 % here
(domain gap, 2026-06-02), so ours train on *this* scene. DVSA make/model
from a readable plate ground-truths that car's crops, so we can build a
right-domain training set straight from the sessions we already capture:

  DVSA label (plate -> make)  x  the car's 4K snaps + BotSORT bboxes
      -> make-labelled crops at the real camera angle / resolution.

Crops are made with the SAME :class:`VehicleCropper` the inference path
uses, so there's no train/inference framing skew. WHERE to crop is the
``crop_mode``: ``"plate"`` (the CLI default since 2026-09-24) crops the
vehicle box holding the car's own plate read on that snap -- certain
identity; the legacy ``"hint"`` crop used the stale fire-time bbox and
missed the labelled car on ~2/3 of snaps (see
:mod:`streettracker.analysis.vehicle_locator`).

Splits are **by car** (plate), never by crop -- a car's frames are
near-duplicates, so mixing them across train/val inflates val.

Make-only for now: model-level labels are too sparse per class. The
trainer reuses :func:`...training.train_one_epoch` / ``evaluate`` (made
head-agnostic) with a single ``make`` head.
"""

from __future__ import annotations

import dataclasses
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from streettracker.analysis.makemodel.bodytype import (
    # ``normalize_make`` + body-type derivation live in ``bodytype`` (so it can
    # be imported here without a cycle); re-exported for existing callers/tests.
    BODY_TYPES,
    body_type_for,
    normalize_make,
)
from streettracker.analysis.makemodel.colour import COLOUR_CLASSES, colour_class_for
from streettracker.analysis.makemodel.cropper import VehicleCropper
from streettracker.analysis.makemodel.dataset import build_eval_transform, build_train_transform
from streettracker.analysis.makemodel.model import (
    SUPPORTED_ARCHS,
    MakeModelNet,
    save_checkpoint,
)
from streettracker.analysis.makemodel.training import (
    TrainConfig,
    evaluate,
    inverse_freq_weights,
    train_one_epoch,
)
from streettracker.analysis.snap_assets import (
    discover_vehicle_snaps,
    load_bbox_index,
    read_ahead,
    resolve_bbox_hint,
)
from streettracker.analysis.track_results import load_dvsa_labels
from streettracker.analysis.vehicle_locator import (
    VehicleBoxCache,
    anchor_plate_bbox,
    load_alpr_reads,
    plate_anchored_box,
)
from streettracker.common.fileio import atomic_write_json, require_json
from streettracker.common.records import DvsaRow
from streettracker.common.session_files import SessionFiles, existing_file

__all__ = [
    "BODY_TYPES",
    "COLOUR_CLASSES",
    "UKMakeDataset",
    "body_type_for",
    "colour_class_for",
    "extract_crops",
    "split_val_cars",
    "normalize_make",
    "train_uk_make",
]

# Non-make training targets -> the manifest key listing that target's present
# classes. ``make`` is special (its classes are the top-level folder set).
_TARGET_MANIFEST_KEY = {"body_type": "body_types", "colour": "colours"}
_CANONICAL_CLASSES = {"body_type": BODY_TYPES, "colour": COLOUR_CLASSES}


def _load_session_labels(session_dir: Path) -> dict[str, DvsaRow]:
    """What the register says of each of a session's plates, and the tracks
    each was read on. Empty for a session that hasn't been looked up."""
    path = existing_file(SessionFiles(session_dir).dvsa_labels)
    return load_dvsa_labels(path) if path is not None else {}


@dataclasses.dataclass(frozen=True, slots=True)
class _Label:
    """What the register says of a car, for each of the three targets. The
    body type is derived from the DVSA model and the colour from the register's
    colour: ``""`` where they say nothing, and that target's dataset then drops
    the car like a missing make."""

    make: str
    body_type: str
    colour: str


@dataclasses.dataclass(slots=True)
class _Cand:
    """A candidate snap for a car, ranked by area before cropping (the hint
    bbox in ``hint`` mode, the plate bbox -- a closeness proxy -- in
    ``plate`` mode)."""

    area: float
    sess: Path
    tid: int
    snap_index: int
    path: Path
    hint: tuple[int, int, int, int] | None = None
    plate_bbox: tuple[float, float, float, float] | None = None


def _gather_labels(
    sessions: list[Path],
) -> tuple[dict[str, _Label], dict[str, list[tuple[Path, int]]]]:
    """Every labelled car by its plate, and the tracks it was read on. A car
    labelled in several sessions keeps the last label."""
    labels: dict[str, _Label] = {}
    tracks: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    for sess in sessions:
        for plate, v in _load_session_labels(sess).items():
            make = normalize_make(v.get("make"))
            if not make:
                continue
            labels[plate] = _Label(
                make=make,
                body_type=body_type_for(v.get("make"), v.get("model")),
                colour=colour_class_for(v.get("primary_colour")),
            )
            for tid in v.get("track_ids", []):
                tracks[plate].append((sess, int(tid)))
    return labels, tracks


def _plate_candidates(sess: Path, plate_of: dict[int, str]) -> tuple[list[tuple[str, _Cand]], int]:
    """The session's snaps on which their own car's plate was read, and how
    many more there are without. No picture is opened yet."""
    # Of the reads only the bbox is kept: holding every session's _alpr.json
    # at once costs GBs.
    reads = load_alpr_reads(sess)
    found: list[tuple[str, _Cand]] = []
    n_unanchored = 0
    for path, tid, snap_index, _cls in discover_vehicle_snaps(sess):
        car = plate_of.get(tid)
        if car is None:
            continue
        pb = anchor_plate_bbox(reads.get((tid, snap_index), []), car)
        if pb is None:
            n_unanchored += 1
            continue
        area = (pb[2] - pb[0]) * (pb[3] - pb[1])  # bigger plate = closer car
        found.append((car, _Cand(area, sess, tid, snap_index, path, plate_bbox=pb)))
    return found, n_unanchored


def _hint_candidates(sess: Path, plate_of: dict[int, str]) -> list[tuple[str, _Cand]]:
    """The session's snaps for which the tracker recorded a box."""
    bbox_index, sub_size = load_bbox_index(sess)
    found: list[tuple[str, _Cand]] = []
    for path, tid, snap_index, _cls in discover_vehicle_snaps(sess):
        car = plate_of.get(tid)
        if car is None:
            continue
        hint = resolve_bbox_hint(path, tid, snap_index, bbox_index, sub_size)
        if hint is None:
            continue
        x1, y1, x2, y2 = hint
        area = max(0, x2 - x1) * max(0, y2 - y1)
        found.append((car, _Cand(area, sess, tid, snap_index, path, hint=hint)))
    return found


def _choose_snaps(
    tracks: dict[str, list[tuple[Path, int]]], *, crop_mode: str, cap: int | None
) -> tuple[dict[str, list[_Cand]], int]:
    """Each car's snaps to crop, the largest (closest) first and ``cap`` at
    most, chosen before any is opened. Also how many snaps were passed over
    for want of the car's own plate read."""
    # Index the tracks per session, so that each session's snaps are listed
    # only once.
    wanted: dict[Path, dict[int, str]] = defaultdict(dict)
    for car, seen in tracks.items():
        for sess, tid in seen:
            wanted[sess][tid] = car
    candidates: dict[str, list[_Cand]] = defaultdict(list)
    n_unanchored = 0
    for sess, plate_of in wanted.items():
        if crop_mode == "plate":
            found, n = _plate_candidates(sess, plate_of)
            n_unanchored += n
        else:
            found = _hint_candidates(sess, plate_of)
        for car, cand in found:
            candidates[car].append(cand)
    for cands in candidates.values():
        cands.sort(key=lambda c: -c.area)
    return {car: cands[:cap] for car, cands in candidates.items()}, n_unanchored


def _crop_all(
    todo: list[tuple[str, _Cand]],
    labels: dict[str, _Label],
    out_dir: Path,
    cropper: VehicleCropper,
    *,
    vehicle_detector: Any,
) -> tuple[list[dict[str, str]], int]:
    """Cut each candidate's car out of its snap and save it. Returns the
    manifest's row for every crop, and how many snaps showed no vehicle at the
    plate."""
    import cv2  # type: ignore[import-untyped]

    caches: dict[Path, VehicleBoxCache] = {}
    samples: list[dict[str, str]] = []
    n_no_vehicle = 0
    pictures = read_ahead(cand.path for _car, cand in todo)
    for done, ((car, cand), image) in enumerate(zip(todo, pictures, strict=True), 1):
        if done % 500 == 0 or done == len(todo):
            print(f"[makemodel-build-uk] {done}/{len(todo)} cropped", flush=True)
        if image is None:
            continue
        box = cand.hint
        if cand.plate_bbox is not None:
            if cand.sess not in caches:
                caches[cand.sess] = VehicleBoxCache(cand.sess, detector=vehicle_detector)
            boxes = caches[cand.sess].boxes(cand.path.name, image)
            around = plate_anchored_box(boxes, cand.plate_bbox)
            if around is None:
                n_no_vehicle += 1
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in around)
            box = (x1, y1, x2, y2)
        crop = cropper.crop(image, box)
        if crop is None:
            continue
        label = labels[car]
        rel = f"{label.make}/{car}_{cand.sess.name}_{cand.tid}_{cand.snap_index}.jpg"
        cv2.imwrite(str(out_dir / rel), crop)
        samples.append(
            {
                "path": rel,
                "make": label.make,
                "car": car,
                "body_type": label.body_type,
                "colour": label.colour,
            }
        )
    for cache in caches.values():
        cache.save()
    return samples, n_no_vehicle


def extract_crops(
    sessions: list[Path],
    out_dir: str | Path,
    *,
    min_cars_per_make: int = 5,
    pad_frac: float = 0.25,
    max_per_car: int | None = None,
    select_top_by_area: int | None = None,
    output_size: int = 224,
    crop_mode: str = "hint",
    vehicle_detector: Any = None,
) -> dict[str, Any]:
    """Crop DVSA-labelled cars from their snaps into ``out_dir/<MAKE>/``.

    Keeps only makes with at least ``min_cars_per_make`` distinct cars
    (rare makes can't be learned or validated). Writes ``manifest.json``
    (``{"makes": [...], "samples": [{"path", "make", "car"}]}``) for the
    by-car split. ``car`` is the plate, so a vehicle recurring across
    sessions stays one car (no cross-split leakage).

    ``select_top_by_area`` keeps only each car's N largest-bbox snaps
    (closest pass = most pixels/detail at 224) instead of all of them --
    the best-view lever for when averaging over distant/oblique snaps
    dilutes the signal. ``None`` keeps all (``max_per_car`` still caps).

    ``output_size`` is the square edge each crop is resized to (224 by
    default). Raise to 384 to keep more of the 4K source detail -- only
    useful while source bboxes exceed it (typically 400-800 px here), so
    re-extract from the snaps rather than upscaling an existing 224 set.

    ``crop_mode`` picks where to crop: ``"hint"`` (legacy stale fire-time
    bbox) or ``"plate"`` (the full-frame vehicle box containing the car's
    own plate read on that snap; snaps without such a read are skipped).
    ``vehicle_detector`` overrides the full-frame YOLO detector (tests).
    """
    if crop_mode not in ("hint", "plate"):
        raise ValueError(f"crop_mode must be 'hint' or 'plate', got {crop_mode!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels, tracks = _gather_labels(sessions)
    make_car_counts = Counter(label.make for label in labels.values())
    kept = {m for m, n in make_car_counts.items() if n >= min_cars_per_make}
    kept_labels = [label for label in labels.values() if label.make in kept]

    cap = select_top_by_area if select_top_by_area is not None else max_per_car
    chosen, n_unanchored = _choose_snaps(
        {car: seen for car, seen in tracks.items() if labels[car].make in kept},
        crop_mode=crop_mode,
        cap=cap,
    )
    for car in chosen:
        (out_dir / labels[car].make).mkdir(exist_ok=True)
    samples, n_no_vehicle = _crop_all(
        [(car, cand) for car, cands in chosen.items() for cand in cands],
        labels,
        out_dir,
        VehicleCropper(pad_frac=pad_frac, output_size=output_size),
        vehicle_detector=vehicle_detector,
    )

    body_types = [b for b in BODY_TYPES if any(s["body_type"] == b for s in samples)]
    colours = [c for c in COLOUR_CLASSES if any(s["colour"] == c for s in samples)]
    manifest = {
        "makes": sorted(kept),
        "body_types": body_types,
        "colours": colours,
        "min_cars_per_make": min_cars_per_make,
        # The per-car crop cap the build used (each car's N largest crops);
        # None = every crop kept.
        "max_per_car": cap,
        "crop_mode": crop_mode,
        "pad_frac": pad_frac,
        "output_size": output_size,
        "samples": samples,
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    body_car_counts = Counter(label.body_type for label in kept_labels if label.body_type)
    colour_car_counts = Counter(label.colour for label in kept_labels if label.colour)
    return {
        "n_makes": len(kept),
        "n_body_types": len(body_types),
        "n_cars_body_labelled": body_car_counts.total(),
        "body_car_counts": dict(body_car_counts),
        "n_colours": len(colours),
        "n_cars_colour_labelled": colour_car_counts.total(),
        "colour_car_counts": dict(colour_car_counts),
        "n_cars": len(kept_labels),
        "n_cars_cropped": len({s["car"] for s in samples}),
        "n_crops": len(samples),
        "crop_mode": crop_mode,
        "n_snaps_unanchored": n_unanchored,
        "n_no_vehicle": n_no_vehicle,
        "make_car_counts": {m: make_car_counts[m] for m in sorted(kept)},
    }


def split_val_cars(
    samples: list[dict[str, Any]],
    *,
    label_field: str = "make",
    val_frac: float = 0.2,
    seed: int = 0,
) -> set[str]:
    """The by-car validation split: deterministic, stratified by the target
    label, so every class with >= 2 cars contributes at least one val car.
    Shared by :class:`UKMakeDataset` and ``makemodel-compare`` so the
    head-to-head scores exactly the cars the trainer held out."""
    car_label: dict[str, str] = {}
    for s in samples:
        if s.get(label_field):
            car_label.setdefault(s["car"], s[label_field])
    cars_by_label: dict[str, list[str]] = defaultdict(list)
    for car, lab in car_label.items():
        cars_by_label[lab].append(car)

    val_cars: set[str] = set()
    for lab, cars in cars_by_label.items():
        cars = sorted(cars)
        # str seed -> stable across runs (not salted like hash()).
        random.Random(f"{seed}:{lab}").shuffle(cars)
        n_val = max(1, round(val_frac * len(cars))) if len(cars) > 1 else 0
        val_cars.update(cars[:n_val])
    return val_cars


@dataclasses.dataclass(slots=True)
class _Sample:
    path: str
    make_index: int
    car: str


class UKMakeDataset(Dataset):
    """One by-car split of an extracted UK crop dataset.

    ``label_field`` selects the training target -- ``"make"`` (default,
    unchanged behaviour) or ``"body_type"``. Samples whose target label
    is empty (an uncovered body-type model) are dropped, so the make and
    body-type views of one corpus share the crops but not the sample set.
    Class names come from the manifest unless injected (the val dataset
    must share the train dataset's class order). The by-car split is
    deterministic + stratified by the target label, so every class with
    >=2 cars contributes at least one val car. Keying the shuffle on the
    label value means the make split is byte-identical to the pre-
    body-type code.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str,
        *,
        label_field: str = "make",
        class_names: tuple[str, ...] | None = None,
        make_names: tuple[str, ...] | None = None,  # back-compat alias
        transform: Any = None,
        val_frac: float = 0.2,
        seed: int = 0,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self._root = Path(dataset_dir)
        self._label_field = label_field
        manifest = require_json(self._root / "manifest.json")

        names = class_names if class_names is not None else make_names
        if names is None:
            if label_field == "make":
                names = tuple(manifest["makes"])
            else:
                # Non-make targets (body_type / colour) resolve their present
                # classes in a fixed canonical order so train + val share it.
                canonical = _CANONICAL_CLASSES.get(label_field, BODY_TYPES)
                present = {s[label_field] for s in manifest["samples"] if s.get(label_field)}
                names = tuple(c for c in canonical if c in present)
        self.class_names = tuple(names)
        self.make_names = self.class_names  # back-compat alias
        idx = {m: i for i, m in enumerate(self.class_names)}
        self._transform = transform

        labelled = [s for s in manifest["samples"] if s.get(label_field)]
        val_cars = split_val_cars(labelled, label_field=label_field, val_frac=val_frac, seed=seed)

        want_val = split == "val"
        self._samples = [
            _Sample(s["path"], idx[s[label_field]], s["car"])
            for s in labelled
            if s[label_field] in idx and ((s["car"] in val_cars) == want_val)
        ]

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, int]]:
        from PIL import Image

        s = self._samples[index]
        image = Image.open(self._root / s.path).convert("RGB")
        out = self._transform(image) if self._transform is not None else image
        return out, {self._label_field: s.make_index}

    def class_counts(self) -> dict[str, list[int]]:
        counts = [0] * len(self.class_names)
        for s in self._samples:
            counts[s.make_index] += 1
        return {self._label_field: counts}


def _open_corpus(
    dataset_dir: str | Path, target: str, config: TrainConfig
) -> tuple[UKMakeDataset, UKMakeDataset]:
    """The corpus's training and validation halves, their classes in one order."""
    train_ds = UKMakeDataset(
        dataset_dir,
        "train",
        label_field=target,
        transform=build_train_transform(config.input_size),
        seed=config.seed,
    )
    val_ds = UKMakeDataset(
        dataset_dir,
        "val",
        label_field=target,
        class_names=train_ds.class_names,
        transform=build_eval_transform(config.input_size),
        seed=config.seed,
    )
    return train_ds, val_ds


def _loaders(
    train_ds: UKMakeDataset, val_ds: UKMakeDataset, config: TrainConfig, *, pin: bool
) -> tuple[DataLoader, DataLoader]:
    train_loader: DataLoader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin,
        drop_last=len(train_ds) >= config.batch_size,
    )
    val_loader: DataLoader = DataLoader(
        val_ds, batch_size=config.batch_size, num_workers=config.num_workers, pin_memory=pin
    )
    return train_loader, val_loader


def _build_model(
    train_ds: UKMakeDataset, target: str, config: TrainConfig, device: torch.device
) -> tuple[MakeModelNet, dict[str, nn.Module]]:
    """The network with its one head, and that head's loss."""
    model = MakeModelNet(
        {target: len(train_ds.class_names)},
        dropout=config.dropout,
        pretrained=config.pretrained,
        arch=config.backbone,
    ).to(device)
    if config.freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad_(False)
    weight = None
    if config.class_weighting:
        weight = inverse_freq_weights(train_ds.class_counts()[target]).to(device)
    return model, {target: nn.CrossEntropyLoss(weight=weight)}


def _crop_meta(dataset_dir: str | Path) -> dict[str, Any]:
    """How the corpus was cropped, for the checkpoint, so inference can
    reproduce it (vehicle_locator.resolve_crop_settings). Legacy corpora carry
    neither key, which keeps their checkpoint metadata byte-identical."""
    manifest = require_json(Path(dataset_dir) / "manifest.json")
    return {
        k_out: manifest[k_in]
        for k_in, k_out in (("crop_mode", "crop_mode"), ("pad_frac", "crop_pad_frac"))
        if k_in in manifest
    }


def train_uk_make(
    dataset_dir: str | Path,
    out_dir: str | Path,
    config: TrainConfig,
    *,
    target: str = "make",
) -> dict:
    """Fine-tune a single-head EfficientNet on the extracted UK crops.

    ``target`` picks the label -- ``"make"`` (default) or ``"body_type"``.
    Reuses the (head-agnostic) train/eval loop with one head +
    inverse-frequency class weighting, checkpointing the best epoch by val
    top-1 to ``<out>/best.pt``. All ``target``-keyed strings interpolate,
    so with ``target="make"`` the per-epoch history keys and stdout rows
    match the pre-body-type trainer. Since 2026-09-24 the preamble line
    ends ``crop=<mode>`` and ``history.json`` records the corpus + its crop
    mode, which the control panel uses to tell comparable runs from
    incomparable ones (both parsers accept the older format).
    """
    torch.manual_seed(config.seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not config.force_cpu else "cpu")
    amp = config.amp and device.type == "cuda"

    train_ds, val_ds = _open_corpus(dataset_dir, target, config)
    class_names = list(train_ds.class_names)
    crop_meta = _crop_meta(dataset_dir)
    train_loader, val_loader = _loaders(train_ds, val_ds, config, pin=device.type == "cuda")
    model, head_losses = _build_model(train_ds, target, config, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    print(
        f"[makemodel-uk] target={target} device={device.type} amp={amp} "
        f"classes={len(class_names)} train_crops={len(train_ds)} val_crops={len(val_ds)}"
        f" crop={crop_meta.get('crop_mode', 'hint')}",
        flush=True,
    )

    ckpt_path = out_path / "best.pt"
    history: list[dict] = []
    best, best_epoch, since = -1.0, -1, 0
    for epoch in range(1, config.epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, head_losses, device, scaler, amp=amp)
        scheduler.step()
        metrics = evaluate(model, val_loader, device, amp=amp)
        m1, m5 = metrics[target][1], metrics[target][5]
        top1 = {f"val_{target}_top1": round(m1, 4)}
        top5 = {f"val_{target}_top5": round(m5, 4)}
        history.append({"epoch": epoch, "train_loss": round(loss, 4), **top1, **top5})
        print(
            f"[makemodel-uk] epoch {epoch}/{config.epochs} loss={loss:.4f} "
            f"{target}@1={m1:.3f} {target}@5={m5:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        if m1 > best:
            best, best_epoch, since = m1, epoch, 0
            metadata = {
                "kind": f"uk_{target}",
                f"{target}_names": class_names,
                "input_size": config.input_size,
                "epoch": epoch,
                **top1,
                **crop_meta,
            }
            save_checkpoint(model, ckpt_path, metadata=metadata)
        else:
            since += 1
            if since >= config.patience:
                print(f"[makemodel-uk] early stop after {epoch} epochs", flush=True)
                break

    summary = {
        "best_epoch": best_epoch,
        f"best_val_{target}_top1": round(best, 4),
        "makes" if target == "make" else f"{target}_names": class_names,
        "history": history,
        # The corpus + its crop mode let the panel tell whether this run's
        # val score is comparable with production's (and find the corpus for
        # makemodel-compare). Legacy corpora record no crop mode -> "hint".
        "corpus": str(dataset_dir),
        "crop_mode": crop_meta.get("crop_mode", "hint"),
        "crop_pad_frac": crop_meta.get("crop_pad_frac"),
        "seed": config.seed,
    }
    atomic_write_json(out_path / "history.json", summary)
    print(
        f"[makemodel-uk] done: best {target}@1={best:.3f} (epoch {best_epoch}) -> {ckpt_path}",
        flush=True,
    )
    return summary


def _discover_labelled_sessions() -> list[Path]:
    """All ``output/session_*`` dirs that carry a DVSA labels file."""
    folders = sorted(Path("output").glob("session_*"))
    return [d for d in folders if existing_file(SessionFiles(d).dvsa_labels) is not None]


def build_main(argv: list[str] | None = None) -> int:
    """CLI: ``streettracker makemodel-build-uk <out_dir>`` -- extract the
    DVSA-labelled crop dataset (auto-discovers labelled sessions)."""
    import argparse

    parser = argparse.ArgumentParser(prog="streettracker makemodel-build-uk")
    parser.add_argument("out_dir", type=Path, help="output crop-dataset dir")
    parser.add_argument(
        "--sessions",
        type=Path,
        nargs="*",
        default=None,
        help="session dirs (default: auto-discover output/session_*/ with DVSA labels)",
    )
    parser.add_argument("--min-cars-per-make", type=int, default=5)
    parser.add_argument("--pad-frac", type=float, default=0.1)
    parser.add_argument("--max-per-car", type=int, default=None)
    parser.add_argument(
        "--top-by-area",
        type=int,
        default=None,
        help="keep only each car's N largest-bbox (closest) snaps -- best-view selection",
    )
    parser.add_argument(
        "--output-size",
        type=int,
        default=224,
        help="square crop edge (px); 384 keeps more 4K detail than the 224 default",
    )
    parser.add_argument(
        "--crop-mode",
        choices=("plate", "hint"),
        default="plate",
        help="plate (default) = crop the vehicle holding the car's own plate read on "
        "that snap (certain identity; needs alpr-run output); hint = legacy stale "
        "fire-time bbox, which misses the labelled car on ~2/3 of snaps",
    )
    args = parser.parse_args(argv)

    sessions = list(args.sessions) if args.sessions else _discover_labelled_sessions()
    if not sessions:
        print("[makemodel-build-uk] no DVSA-labelled sessions found")
        return 1
    print(
        f"[makemodel-build-uk] {len(sessions)} session(s) -> {args.out_dir} "
        f"(crop mode {args.crop_mode})"
    )
    stats = extract_crops(
        sessions,
        args.out_dir,
        min_cars_per_make=args.min_cars_per_make,
        pad_frac=args.pad_frac,
        max_per_car=args.max_per_car,
        select_top_by_area=args.top_by_area,
        output_size=args.output_size,
        crop_mode=args.crop_mode,
    )
    if args.crop_mode == "plate":
        print(
            f"[makemodel-build-uk] plate-anchored: {stats['n_cars_cropped']} cars have crops; "
            f"skipped {stats['n_snaps_unanchored']} snaps without their plate read, "
            f"{stats['n_no_vehicle']} with no vehicle box at the plate"
        )
    print(
        f"[makemodel-build-uk] {stats['n_makes']} makes, {stats['n_cars']} cars, "
        f"{stats['n_crops']} crops"
    )
    for mk, n in sorted(stats["make_car_counts"].items(), key=lambda x: -x[1]):
        print(f"  {mk:<16}{n}")
    bl = stats["n_cars_body_labelled"]
    print(
        f"[makemodel-build-uk] body types: {stats['n_body_types']} classes, "
        f"{bl}/{stats['n_cars']} cars labelled ({100 * bl / max(1, stats['n_cars']):.0f}%)"
    )
    for bt, n in sorted(stats["body_car_counts"].items(), key=lambda x: -x[1]):
        print(f"  {bt:<16}{n}")
    cl = stats["n_cars_colour_labelled"]
    print(
        f"[makemodel-build-uk] colours: {stats['n_colours']} classes, "
        f"{cl}/{stats['n_cars']} cars labelled ({100 * cl / max(1, stats['n_cars']):.0f}%)"
    )
    for col, n in sorted(stats["colour_car_counts"].items(), key=lambda x: -x[1]):
        print(f"  {col:<16}{n}")
    return 0


def train_main(argv: list[str] | None = None) -> int:
    """CLI: ``streettracker makemodel-train-uk <crops_dir>`` -- train the
    make classifier on an extracted dataset. A real entry point, so
    ``--num-workers > 0`` works (unlike a stdin heredoc)."""
    import argparse

    defaults = TrainConfig()
    parser = argparse.ArgumentParser(prog="streettracker makemodel-train-uk")
    parser.add_argument("crops_dir", type=Path, help="makemodel-build-uk output dir")
    parser.add_argument("--out", type=Path, default=Path("runs/uk_make"))
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument(
        "--input-size",
        type=int,
        default=defaults.input_size,
        help="square model input resolution (px); 384 = higher-detail crops vs 224 default",
    )
    parser.add_argument(
        "--backbone",
        choices=SUPPORTED_ARCHS,
        default=defaults.backbone,
        help="EfficientNet backbone; b4 (380px) / b5 (456px) / b6 (528px) / b7 (600px) "
        "are compound-scaled for hi-res crops (b6+ wants --batch-size 4 on a 10GB GPU)",
    )
    parser.add_argument(
        "--target",
        choices=("make", "body_type", "colour"),
        default="make",
        help="label to train (default make; body_type = coarse hatchback/suv/... head; "
        "colour = white/silver/grey/black/... head)",
    )
    parser.add_argument(
        "--freeze-backbone", action="store_true", help="linear-probe (frozen backbone)"
    )
    parser.add_argument("--no-class-weighting", action="store_true")
    parser.add_argument(
        "--no-pretrained", action="store_true", help="skip ImageNet init (debug/tests)"
    )
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)

    if not (args.crops_dir / "manifest.json").exists():
        print(
            f"[makemodel-train-uk] no manifest.json in {args.crops_dir} "
            f"-- run makemodel-build-uk first"
        )
        return 1
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        dropout=args.dropout,
        patience=args.patience,
        input_size=args.input_size,
        backbone=args.backbone,
        freeze_backbone=args.freeze_backbone,
        class_weighting=not args.no_class_weighting,
        pretrained=not args.no_pretrained,
        force_cpu=args.cpu,
    )
    manifest_key = _TARGET_MANIFEST_KEY.get(args.target)
    if manifest_key and not require_json(args.crops_dir / "manifest.json").get(manifest_key):
        print(
            f"[makemodel-train-uk] this corpus has no {args.target} labels "
            f"-- rebuild with makemodel-build-uk to add them"
        )
        return 1
    train_uk_make(args.crops_dir, args.out, config, target=args.target)
    return 0
