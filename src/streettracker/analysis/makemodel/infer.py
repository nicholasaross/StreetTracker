"""Run the make classifier over a closed session's 4K snaps.

The off-device, batch counterpart to ``makemodel-train-uk``. Mirrors
``alpr-run``: read the session's ``*_main_*.jpg`` snaps, crop each to the
*tracked* vehicle (so we classify the same car the plate detector targets,
not whichever is largest in frame), run the fine-tuned EfficientNet, and
write::

    <session>_makemodel.json           # per-image top-k candidates
    <session>_makemodel_by_track.json  # per-track confidence-weighted best

The network predicts the make alone. The rows keep their ``model`` and
``year`` fields, always null, because the files' readers expect them. The
crop edge defaults to the checkpoint's recorded ``input_size``, so a promoted
model needs no flags.

CLI::

    streettracker makemodel <session_dir>
        [--model PATH]            # default: analysis/makemodel/models/makemodel_b0.pt
        [--top-k 5] [--conf-threshold 0.4] [--pad-frac 0.25]
        [--input-size N]          # default: checkpoint's, else 224
        [--limit N] [--cpu]

The predictions stay in these two files: nothing writes them onto
``data.json``. ``vehicles`` and the sites read them from here and mark a make
they take ``make_model_source = "cnn"``.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from streettracker.analysis.makemodel.session_infer import Box, SessionInference, SnapClassifier
from streettracker.common.records import MakeSnapRow, MakeTrackRow

if TYPE_CHECKING:
    import argparse

    import numpy as np

    from streettracker.analysis.vehicle_locator import SnapVehicleLocator

# Where the production checkpoint lives (gitignored: it is a GitHub Release
# asset). The panel's promote playbook copies a trained best.pt here.
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "makemodel_b0.pt"

# Inference pad for checkpoints that don't record their training pad (every
# model before 2026-09). Kept as-is so their predictions don't shift.
LEGACY_PAD_FRAC = 0.25


@dataclasses.dataclass(slots=True)
class Candidate:
    """One ranked (make, model, year, conf) prediction for a snap.

    ``model`` and ``year`` are always ``None``: the network predicts the
    make alone."""

    make: str
    model: str | None
    year: int | None
    conf: float


class MakeModelClassifier(SnapClassifier):
    """Loaded checkpoint + cropper + preprocessing, ready to classify
    a 4K snap given the tracked vehicle's bbox."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cpu",
        top_k: int = 5,
        pad_frac: float | None = None,
        input_size: int | None = None,
        crop_mode: str = "auto",
    ) -> None:
        # The crop edge must match the model's training resolution, and the
        # crop mode + pad follow the checkpoint's training corpus when it
        # recorded them; legacy checkpoints keep hint crops at pad 0.25.
        super().__init__(
            checkpoint,
            device=device,
            pad_frac=pad_frac,
            input_size=input_size,
            crop_mode=crop_mode,
            legacy_pad_frac=LEGACY_PAD_FRAC,
        )
        self.make_names: tuple[str, ...] = tuple(self.meta.get("make_names") or ())
        if not self.make_names:
            raise ValueError(
                f"{checkpoint} is not a UK make model: its metadata has no 'make_names'"
            )
        self.top_k = top_k

    @torch.no_grad()
    def classify(self, image_bgr: np.ndarray, bbox_hint: Box | None) -> list[Candidate]:
        """The ``top_k`` likeliest makes for the hinted vehicle.

        Returns ``[]`` when there's no usable bbox (no hint, or a
        degenerate crop) -- the make needs the car localised; the
        full 4K frame isn't a single-vehicle crop.
        """
        logits = self._logits(image_bgr, bbox_hint)
        if logits is None:
            return []

        probs = torch.softmax(logits["make"], dim=1)[0]
        k = min(self.top_k, probs.shape[0])
        confs, idxs = probs.topk(k)
        return [
            Candidate(self.make_names[idx], None, None, float(conf))
            for conf, idx in zip(confs.tolist(), idxs.tolist(), strict=True)
        ]


def aggregate_by_track(
    per_image_rows: list[MakeSnapRow], conf_threshold: float
) -> list[MakeTrackRow]:
    """Confidence-weighted vote of each snap's top-1 into a per-track best.

    For each track, sum the top-1 confidence per (make, model) across its
    snaps and take the argmax. ``conf`` is the winning class's best single
    read; ``n_high_conf_reads`` counts snaps whose top-1 cleared the
    threshold. If no read clears it, make/model/year are emitted as
    ``None`` (low-confidence track) while ``conf`` is kept for debugging.
    """
    by_track: dict[int, list[MakeSnapRow]] = defaultdict(list)
    for row in per_image_rows:
        if row["top_k"]:
            by_track[row["track_id"]].append(row)

    tracks: list[MakeTrackRow] = []
    for tid in sorted(by_track):
        rows = by_track[tid]
        weight: dict[tuple[str, str | None, int | None], float] = defaultdict(float)
        best_conf: dict[tuple[str, str | None, int | None], float] = defaultdict(float)
        n_high = 0
        for row in rows:
            top = row["top_k"][0]
            key = (top["make"], top["model"], top["year"])
            weight[key] += top["conf"]
            best_conf[key] = max(best_conf[key], top["conf"])
            if top["conf"] >= conf_threshold:
                n_high += 1
        best_key = max(weight, key=lambda k: weight[k])
        make, model, year = best_key
        conf = best_conf[best_key]
        confident = conf >= conf_threshold
        tracks.append(
            {
                "track_id": tid,
                "make": make if confident else None,
                "model": model if confident else None,
                "year": year if confident else None,
                "conf": round(conf, 4),
                "n_high_conf_reads": n_high,
                "n_reads": len(rows),
            }
        )
    return tracks


class MakeInference(SessionInference[MakeModelClassifier, MakeSnapRow, MakeTrackRow]):
    tag = "makemodel"
    default_conf_threshold = 0.4
    train_command = "streettracker makemodel-train-uk ..."
    pad_help = "crop context pad (default: the checkpoint's training pad, else 0.25)"
    input_size_help = (
        "crop edge px fed to the model (default: the checkpoint's recorded "
        "input_size, else 224). The UK B0@512 model wants 512."
    )
    progress_every = 100

    def default_model(self) -> Path:
        return DEFAULT_MODEL

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--top-k", type=int, default=5)

    def load(self, args: argparse.Namespace, device: str) -> MakeModelClassifier:
        return MakeModelClassifier(
            args.model,
            device=device,
            top_k=args.top_k,
            pad_frac=args.pad_frac,
            input_size=args.input_size,
            crop_mode=args.crop_mode,
        )

    def describe(self, clf: MakeModelClassifier) -> str:
        return f"{len(clf.make_names)} makes (make-only)"

    def predict(
        self, clf: MakeModelClassifier, image: np.ndarray | None, box: Box | None
    ) -> dict[str, Any]:
        cands = clf.classify(image, box) if image is not None else []
        return {"top_k": [dataclasses.asdict(c) for c in cands]}

    def aggregate(self, rows: list[MakeSnapRow], conf_threshold: float) -> list[MakeTrackRow]:
        return aggregate_by_track(rows, conf_threshold)

    def top_one(self, row: MakeSnapRow) -> tuple[object, float] | None:
        if not row.get("top_k"):
            return None
        top = row["top_k"][0]
        return (top["make"], top["model"], top["year"]), float(top["conf"])

    def summary(
        self,
        by_track: list[MakeTrackRow],
        conf_threshold: float,
        n_no_box: int,
        locator: SnapVehicleLocator,
    ) -> str:
        n_conf = sum(1 for t in by_track if t["make"] is not None)
        return (
            f"{len(by_track)} tracks classified, {n_conf} above conf "
            f"{conf_threshold} ({n_no_box} snaps had no vehicle box; crop sources "
            f"{dict(locator.source_counts)})"
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``streettracker makemodel <session_dir>``."""
    return MakeInference().main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
