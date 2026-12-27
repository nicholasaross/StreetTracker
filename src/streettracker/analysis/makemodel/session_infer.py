"""What the make, body-type and colour inference commands share.

``streettracker makemodel`` / ``bodytype`` / ``colour`` all do the same job
with a different head: read a closed session's vehicle 4K snaps, crop each to
the tracked car, run a fine-tuned EfficientNet over the crop, and write a
per-image file and a per-track file. Until 2026-11 each command carried its
own copy of that (:mod:`infer`, :mod:`bodytype_infer`, :mod:`colour_infer`,
about 85 % the same), so a fix had to be made three times. ``streettracker
classify`` (:mod:`classify`) does all three in one pass.

This module holds the common parts:

* :class:`SnapClassifier`: a loaded checkpoint with the crop and the
  preprocessing its training corpus used;
* :class:`TopOneClassifier`: a single softmax head with named classes (body
  type, colour), giving the top class per crop;
* :func:`aggregate_top_one`: the per-track vote for such a head;
* :class:`SessionInference`: one command, with the steps that depend on its
  head left to a subclass;
* :func:`run_commands`: the pass over a session's snaps, for one command or
  for several that share it, from checking the arguments to the files written.

What each command prints is read by the control panel, and what it writes is
read by ``/stats`` and the showcase, so the three commands' output is kept
exactly as it was. Two fields were added on 2026-11-15: each per-image row's
``box`` (the crop, in snap pixels) and the per-track file's
``stationary_guard`` (the guard's thresholds, when the guard was on).

**Only the changed crops** (``--only-changed``). The stationary-vehicle guard
of 2026-11-14 changes the crop of 1.8 % of the median session's snaps (5 %
over every session on 2026-11-15). Classifying every snap again to fix those
would take about a day for the three heads over ``output/``, so this keeps each
saved row whose crop is the same and classifies only the others. A saved row
names its crop (``box``); one written before 2026-11-15 does not, and was made
without the guard, so its crop is the guard-free choice from the cached
vehicle boxes, checked against the row's own ``crop_source``. A few kept rows
are classified again to check the file came from the same checkpoint
(:data:`SPOT_CHECKS`); if any differ, every snap is classified.
"""

from __future__ import annotations

import abc
import argparse
import json
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast

import torch

from streettracker.analysis.alpr.fullframe import load_road_polygon
from streettracker.analysis.makemodel.cropper import VehicleCropper
from streettracker.analysis.makemodel.dataset import IMAGENET_MEAN, IMAGENET_STD
from streettracker.analysis.makemodel.model import load_checkpoint
from streettracker.analysis.snap_assets import (
    discover_vehicle_snaps,
    image_size,
    read_ahead,
    read_image,
    snap_rate,
    took_no_vehicle_snaps,
)
from streettracker.analysis.vehicle_locator import SnapVehicleLocator, resolve_crop_settings
from streettracker.common.fileio import atomic_write_text, read_json
from streettracker.common.records import SnapRow
from streettracker.common.session_files import SessionFiles

if TYPE_CHECKING:
    import numpy as np

_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)

Box = tuple[int, int, int, int]
Snap = tuple[Path, int, int, str]

#: A command's per-image row and its per-track row, of which each head has its
#: own (:mod:`streettracker.common.records`).
R = TypeVar("R", bound=SnapRow)
V = TypeVar("V")

# The keys every per-image row starts with; the head's own fields follow.
_ROW_HEAD = ("track_id", "snap_index", "image", "has_bbox", "crop_source", "box")

#: ``--only-changed`` classifies this many kept rows again, spread over the
#: session, to check the saved file came from this checkpoint...
SPOT_CHECKS = 8
#: ...and a row counts as the same when its top class is, and its
#: confidence is within this. A rerun on the same GPU agrees to about 1e-4;
#: another checkpoint is out by far more than this on some of eight rows.
SPOT_CHECK_CONF_TOL = 0.02


class SnapClassifier:
    """A loaded checkpoint, with the crop and preprocessing to feed it.

    The crop edge is the checkpoint's recorded ``input_size`` (224 for the
    checkpoints that don't record one), and the crop mode and pad follow the
    corpus the checkpoint was trained on when it recorded them. A checkpoint
    from before 2026-09 recorded neither: it keeps the legacy ``hint`` crop at
    ``legacy_pad_frac``, so its predictions don't shift.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cpu",
        pad_frac: float | None = None,
        input_size: int | None = None,
        crop_mode: str = "auto",
        legacy_pad_frac: float,
    ) -> None:
        self.device = torch.device(device)
        self.model, self.meta = load_checkpoint(checkpoint, map_location=self.device)
        self.input_size: int = input_size or int(self.meta.get("input_size") or 224)
        self.crop_mode, self.pad_frac = resolve_crop_settings(
            self.meta, crop_mode, pad_frac, legacy_pad_frac
        )
        self._cropper = VehicleCropper(pad_frac=self.pad_frac, output_size=self.input_size)
        self._mean = _MEAN.to(self.device)
        self._std = _STD.to(self.device)

    def _preprocess(self, crop_bgr: np.ndarray) -> torch.Tensor:
        import numpy as np

        # The cropper outputs an NxN BGR uint8 crop -> RGB CHW float, ImageNet norm.
        rgb = np.ascontiguousarray(crop_bgr[:, :, ::-1])
        tensor = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float().div_(255.0)
        return (tensor - self._mean) / self._std

    def _logits(
        self, image_bgr: np.ndarray, bbox_hint: Box | None
    ) -> dict[str, torch.Tensor] | None:
        """Every head's logits for the hinted vehicle, or ``None`` when there
        is no usable box (no hint, or a degenerate crop). The car has to be
        localised: the full 4K frame is not a single-vehicle crop."""
        crop = self._cropper.crop(image_bgr, bbox_hint)
        if crop is None:
            return None
        logits: dict[str, torch.Tensor] = self.model(self._preprocess(crop).unsqueeze(0))
        return logits


class TopOneClassifier(SnapClassifier):
    """A checkpoint with one softmax head over named classes.

    ``head`` is the head's name in the checkpoint (its class names are the
    metadata's ``<head>_names``); ``label`` is how error messages name the
    model. ``DEFAULT_PAD_FRAC`` is the pad for a checkpoint that didn't record
    its own.
    """

    head: ClassVar[str]
    label: ClassVar[str]
    DEFAULT_PAD_FRAC: ClassVar[float] = 0.1

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str = "cpu",
        pad_frac: float | None = None,
        input_size: int | None = None,
        crop_mode: str = "auto",
    ) -> None:
        super().__init__(
            checkpoint,
            device=device,
            pad_frac=pad_frac,
            input_size=input_size,
            crop_mode=crop_mode,
            legacy_pad_frac=self.DEFAULT_PAD_FRAC,
        )
        if self.head not in self.model.head_sizes:
            raise ValueError(
                f"checkpoint {checkpoint} is not a {self.label} model "
                f"(heads: {sorted(self.model.head_sizes)})"
            )
        self.class_names: tuple[str, ...] = tuple(self.meta.get(f"{self.head}_names") or ())
        if not self.class_names:
            raise ValueError(f"{self.label} checkpoint is missing '{self.head}_names' metadata")

    @torch.no_grad()
    def classify(self, image_bgr: np.ndarray, bbox_hint: Box | None) -> tuple[str, float] | None:
        """Top-1 ``(class, conf)`` for the hinted vehicle, or ``None`` when
        there is no usable box."""
        logits = self._logits(image_bgr, bbox_hint)
        if logits is None:
            return None
        probs = torch.softmax(logits[self.head], dim=1)[0]
        conf, idx = probs.max(dim=0)
        return self.class_names[int(idx)], float(conf)


def aggregate_top_one(
    per_image_rows: Iterable[Mapping[str, Any]],
    conf_threshold: float,
    *,
    field: str,
    source_field: str | None = None,
) -> list[dict[str, Any]]:
    """Confidence-weighted vote of each snap's top-1 into a per-track best.

    Sums each class's top-1 confidence across a track's snaps and takes the
    argmax. ``field`` is emitted only when the winner's best single read
    clears ``conf_threshold`` (else ``None``); ``conf`` is kept regardless,
    for debugging. With ``source_field``, each row also says the value is a
    prediction (``"cnn"``), to tell it from a register value.

    The head's name is a field name here, so the rows have no type of their
    own: each head's ``aggregate_by_track`` names them.
    """
    by_track: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in per_image_rows:
        if row[field] is not None:
            by_track[row["track_id"]].append(row)

    tracks: list[dict[str, Any]] = []
    for tid in sorted(by_track):
        rows = by_track[tid]
        weight: dict[str, float] = defaultdict(float)
        best_conf: dict[str, float] = defaultdict(float)
        n_high = 0
        for row in rows:
            name, c = row[field], row["conf"]
            weight[name] += c
            best_conf[name] = max(best_conf[name], c)
            if c >= conf_threshold:
                n_high += 1
        best = max(weight, key=lambda k: weight[k])
        conf = best_conf[best]
        track: dict[str, Any] = {"track_id": tid, field: best if conf >= conf_threshold else None}
        if source_field is not None:
            track[source_field] = "cnn"
        track.update(conf=round(conf, 4), n_high_conf_reads=n_high, n_reads=len(rows))
        tracks.append(track)
    return tracks


C = TypeVar("C", bound=SnapClassifier)


def shared_arguments() -> argparse.ArgumentParser:
    """The arguments that mean the same to every inference command, and are
    the only ones ``classify`` takes. For ``ArgumentParser(parents=...)``."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("session_dir", type=Path, help="closed session directory")
    parser.add_argument(
        "--road-polygon",
        type=Path,
        default=Path(".claude/triggers_proposal.json"),
        help="road outline (vertices_frac) for the fullframe on-road filter",
    )
    parser.add_argument("--limit", type=int, default=0, help="first N snaps only (0=all)")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA present")
    parser.add_argument(
        "--only-changed",
        action="store_true",
        help="keep the saved per-image rows whose crop is unchanged and classify only the "
        "other snaps (how the stationary-vehicle guard is applied to a session inferred "
        "before it); every snap is classified when there are no saved rows or a spot "
        "check finds they came from another checkpoint",
    )
    return parser


class SessionInference(abc.ABC, Generic[C, R, V]):
    """One inference command: ``streettracker <tag> <session_dir>``, with its
    classifier and the types of its per-image and per-track rows.

    A subclass says how to load its classifier, what a snap's row holds, how
    rows become tracks and how to sum the run up. :meth:`main` runs the
    command alone; :func:`run_commands` is what it runs, and can take several
    commands through the same pass.

    The lines printed are an interface: the control panel shows the
    ``[tag] wrote ...`` lines and scans the rest for trouble. Don't reword
    them without changing ``control/progress.py`` and its tests.
    """

    #: The command's name: the print prefix and the output files' stem.
    tag: ClassVar[str]
    default_conf_threshold: ClassVar[float]
    #: The command that trains this head, quoted when the checkpoint is missing.
    train_command: ClassVar[str]
    pad_help: ClassVar[str]
    input_size_help: ClassVar[str] = (
        "crop edge px fed to the model (default: the checkpoint's recorded input_size, else 224)"
    )
    #: Print a progress line every this many snaps (and after the last).
    progress_every: ClassVar[int] = 200

    # ---- what a subclass supplies -------------------------------------

    @abc.abstractmethod
    def default_model(self) -> Path:
        """The production checkpoint ``--model`` defaults to. A method, so it
        is read when the command runs, not when the module is imported."""

    @abc.abstractmethod
    def load(self, args: argparse.Namespace, device: str) -> C:
        """Build the classifier from the parsed arguments."""

    @abc.abstractmethod
    def describe(self, clf: C) -> str:
        """The classifier's heads, for the first line printed."""

    @abc.abstractmethod
    def predict(self, clf: C, image: np.ndarray | None, box: Box | None) -> dict[str, Any]:
        """The head's fields of one snap's row. ``image`` is ``None`` for a
        snap that could not be read."""

    @abc.abstractmethod
    def aggregate(self, rows: list[R], conf_threshold: float) -> list[V]:
        """Per-track rows from the per-image ones."""

    @abc.abstractmethod
    def top_one(self, row: R) -> tuple[object, float] | None:
        """A per-image row's top prediction and its confidence, or ``None``
        for a row with no prediction. Used to check saved rows."""

    @abc.abstractmethod
    def summary(
        self,
        by_track: list[V],
        conf_threshold: float,
        n_no_box: int,
        locator: SnapVehicleLocator,
    ) -> str:
        """The last line printed, after the tag."""

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:  # noqa: B027
        """Arguments only this command takes. None by default."""

    # ---- the command --------------------------------------------------

    def build_parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog=f"streettracker {self.tag}", parents=[shared_arguments()]
        )
        parser.add_argument(
            "--model", type=Path, default=self.default_model(), help="checkpoint .pt"
        )
        self.add_arguments(parser)
        parser.add_argument("--conf-threshold", type=float, default=self.default_conf_threshold)
        parser.add_argument("--pad-frac", type=float, default=None, help=self.pad_help)
        parser.add_argument(
            "--crop-mode",
            choices=("auto", "hint", "fullframe"),
            default="auto",
            help="where to crop the car: auto (default) = what the checkpoint was trained "
            "on (fullframe for plate-anchored corpora, legacy hint otherwise); fullframe = "
            "plate-anchored / nearest on-road vehicle; hint = stale fire-time bbox",
        )
        parser.add_argument("--input-size", type=int, default=None, help=self.input_size_help)
        return parser

    def main(self, argv: list[str] | None = None) -> int:
        return run_commands([(self, self.build_parser().parse_args(argv))], self.tag)

    def begin(
        self, clf: C, locator: SnapVehicleLocator, snaps: list[Snap], args: argparse.Namespace
    ) -> tuple[list[R | None], set[int]]:
        """The rows to start from, one per snap (``None`` for those with no
        row yet), and the positions of the snaps to classify."""
        if args.only_changed:
            img_path, _ = self._files(args.session_dir)
            saved = _saved_rows(img_path)
            if saved is not None:
                return self._keep_unchanged(clf, locator, snaps, saved)
            print(f"[{self.tag}] no saved rows in {img_path.name}; classifying every snap")
        return [None] * len(snaps), set(range(len(snaps)))

    def row(
        self, clf: C, snap: Snap, crop: tuple[Box | None, str | None], image: np.ndarray | None
    ) -> R:
        """One snap's row of the per-image file. ``crop`` is the locator's
        answer for it: the car's box, and the rule that chose it."""
        path, track_id, snap_index, _cls = snap
        box, source = crop
        return self._whole_row(
            _row_head(path, track_id, snap_index, box, source), self.predict(clf, image, box)
        )

    @staticmethod
    def _whole_row(head: SnapRow, prediction: Mapping[str, Any]) -> R:
        """The start that every row has, and the head's own fields after it."""
        return cast("R", {**head, **prediction})

    def write(
        self, rows: list[R | None], locator: SnapVehicleLocator, args: argparse.Namespace
    ) -> str:
        """Write the per-image and the per-track file. Returns the line that
        sums the run up."""
        per_image = [row for row in rows if row is not None]
        n_no_box = sum(1 for row in per_image if not row["has_bbox"])
        by_track = self.aggregate(per_image, args.conf_threshold)

        img_path, track_path = self._files(args.session_dir)
        stamp = {} if locator.rule is None else {"stationary_guard": locator.rule}
        atomic_write_text(img_path, json.dumps(per_image, indent=2))
        atomic_write_text(track_path, json.dumps({**stamp, "tracks": by_track}, indent=2))
        print(f"[{self.tag}] wrote {img_path}")
        print(f"[{self.tag}] wrote {track_path}")
        return f"[{self.tag}] {self.summary(by_track, args.conf_threshold, n_no_box, locator)}"

    def _files(self, session_dir: Path) -> tuple[Path, Path]:
        """The per-image and the per-track file. :class:`SessionFiles` calls
        them by the command's tag."""
        files = SessionFiles(session_dir)
        return getattr(files, self.tag), getattr(files, f"{self.tag}_by_track")

    # ---- --only-changed -----------------------------------------------

    def _keep_unchanged(
        self,
        clf: C,
        locator: SnapVehicleLocator,
        snaps: list[Snap],
        saved: dict[tuple[int, int], R],
    ) -> tuple[list[R | None], set[int]]:
        """The saved rows whose crop is unchanged (``None`` for the others),
        and the positions of the snaps to classify."""
        rows: list[R | None] = []
        todo: set[int] = set()
        for i, (path, tid, snap_index, _cls) in enumerate(snaps):
            row = self._unchanged(locator, saved.get((tid, snap_index)), path, tid, snap_index)
            rows.append(row)
            if row is None:
                todo.add(i)

        tag = f"[{self.tag}]"
        differ, checked = self._spot_check(clf, locator, snaps, rows)
        if differ:
            print(
                f"{tag} {differ} of {checked} saved rows checked differ from this "
                f"checkpoint's; classifying every snap"
            )
            return rows, set(range(len(snaps)))
        print(
            f"{tag} kept {len(snaps) - len(todo)} saved rows whose crop is unchanged; "
            f"{len(todo)} snaps to classify"
        )
        return rows, todo

    def _unchanged(
        self,
        locator: SnapVehicleLocator,
        saved: R | None,
        path: Path,
        track_id: int,
        snap_index: int,
    ) -> R | None:
        """A snap's saved row, if the crop it was made from is the snap's
        crop now (read from the cached vehicle boxes), else ``None``."""
        if saved is None:
            return None
        row: SnapRow = saved  # mypy checks no .get() on an R
        size = image_size(path)
        now = locator.locate_cached(path, track_id, snap_index, size) if size else None
        if now is None:
            return None
        if "box" in row:
            was = (_as_box(row["box"]), row.get("crop_source"))
        else:
            # Written before rows named their crop, so without the guard.
            # The row's own crop source says whether that choice is still
            # the one it was made from.
            was = locator.unguarded(track_id, snap_index)
            if (row.get("crop_source"), row.get("has_bbox")) != (was[1], was[0] is not None):
                return None
        if was != now:
            return None
        prediction = {k: v for k, v in row.items() if k not in _ROW_HEAD}
        return self._whole_row(_row_head(path, track_id, snap_index, *now), prediction)

    def _spot_check(
        self,
        clf: C,
        locator: SnapVehicleLocator,
        snaps: list[Snap],
        rows: list[R | None],
    ) -> tuple[int, int]:
        """Classify up to :data:`SPOT_CHECKS` kept rows again, spread over
        the session, and replace them. Returns how many differed, of how
        many checked."""
        kept = [i for i, row in enumerate(rows) if row is not None and self.top_one(row)]
        n = min(SPOT_CHECKS, len(kept))
        differ = 0
        for i in (kept[k * len(kept) // n] for k in range(n)):
            path, tid, snap_index, _cls = snaps[i]
            image = read_image(path)
            fresh = self.row(clf, snaps[i], locator.locate(path, tid, snap_index, image), image)
            old = rows[i]
            if old is None or not _same_prediction(self.top_one(old), self.top_one(fresh)):
                differ += 1
            rows[i] = fresh
        return differ, n


@dataclass(slots=True)
class _Part:
    """One command's part in a pass over the snaps."""

    command: SessionInference[Any, Any, Any]
    args: argparse.Namespace
    clf: SnapClassifier
    #: One per snap, ``None`` until it is classified.
    rows: list[Any] = field(default_factory=list)
    #: The positions of the snaps still to classify.
    todo: set[int] = field(default_factory=set)


def run_commands(
    commands: Sequence[tuple[SessionInference[Any, Any, Any], argparse.Namespace]], tag: str
) -> int:
    """Take ``commands``, each with its parsed arguments, through one pass
    over a session's snaps. Returns the exit code.

    A snap is opened once, and its car found once, however many commands
    there are, and each writes the two files it writes when run alone. The
    lines about the pass as a whole carry ``tag``, the others their command's.
    """
    shared = commands[0][1]  # the arguments of `shared_arguments` are the same in all
    session_dir: Path = shared.session_dir
    if not session_dir.is_dir():
        print(f"[{tag}] not a directory: {session_dir}")
        return 2
    for command, args in commands:
        if not args.model.exists():
            print(_no_checkpoint(command, args.model, alone=len(commands) == 1))
            return 1

    device = "cuda" if (torch.cuda.is_available() and not shared.cpu) else "cpu"
    parts = [_Part(command, args, command.load(args, device)) for command, args in commands]
    crop_mode = parts[0].clf.crop_mode
    if any(part.clf.crop_mode != crop_mode for part in parts):
        wants = ", ".join(f"{part.command.tag} {part.clf.crop_mode}" for part in parts)
        print(f"[{tag}] the checkpoints need different crops ({wants}): run them one by one")
        return 1

    snaps = discover_vehicle_snaps(session_dir)
    if not snaps and not took_no_vehicle_snaps(session_dir):
        print(f"[{tag}] no vehicle_*_main_*.jpg snaps in {session_dir}")
        return 1
    if shared.limit > 0:
        snaps = snaps[: shared.limit]
    locator = SnapVehicleLocator(
        session_dir,
        crop_mode,
        road_polygon_frac=(
            load_road_polygon(shared.road_polygon, log_prefix=f"[{tag}]")
            if crop_mode == "fullframe"
            else None
        ),
    )
    for part in parts:
        print(
            f"[{part.command.tag}] {len(snaps)} snaps; {locator.n_bboxes} per-snap bboxes; "
            f"device={device}; {part.command.describe(part.clf)}; "
            f"input={part.clf.input_size}px; crop={crop_mode} pad={part.clf.pad_frac}"
        )
    for part in parts:
        part.rows, part.todo = part.command.begin(part.clf, locator, snaps, part.args)

    start = time.perf_counter()
    every = min(part.command.progress_every for part in parts)
    n_classified = _classify(parts, locator, snaps, progress_every=every)
    took = time.perf_counter() - start

    # Which vehicles are stopped in the road is only known once every
    # snap's boxes are in. Classify again the few snaps whose crop that
    # changes (none, when an earlier command already filled the cache).
    again = set(locator.settle())
    changed = {i for i, (_path, tid, n, _cls) in enumerate(snaps) if (tid, n) in again}
    for part in parts:
        part.todo = changed
    _classify(parts, locator, snaps)
    if locator.n_refused:
        print(
            f"[{tag}] stationary vehicles: {locator.n_refused} crops refused "
            f"({locator.n_left_without} snaps left with no crop)"
        )

    locator.close()
    summaries = [part.command.write(part.rows, locator, part.args) for part in parts]
    speed = [f"[{tag}] {snap_rate(n_classified, took)}"] if n_classified else []
    # The panel shows the last line as the job's summary: a command's own when
    # it ran alone, the one about the whole pass when it did not.
    print("\n".join([*speed, *summaries] if len(parts) == 1 else [*summaries, *speed]))
    return 0


def _classify(
    parts: list[_Part], locator: SnapVehicleLocator, snaps: list[Snap], *, progress_every: int = 0
) -> int:
    """Open each snap that a part has yet to classify, and give every such
    part its row. Prints progress every ``progress_every`` snaps (0: never)
    and after the last. Returns the number of snaps."""
    positions = sorted(set[int]().union(*(part.todo for part in parts)))
    pictures = read_ahead(
        None if locator.nothing_to_crop(*snaps[i][:3]) else snaps[i][0] for i in positions
    )
    for n, (i, image) in enumerate(zip(positions, pictures, strict=True), 1):
        crop = locator.locate(*snaps[i][:3], image)
        for part in parts:
            if i in part.todo:
                part.rows[i] = part.command.row(part.clf, snaps[i], crop, image)
        if progress_every and (n % progress_every == 0 or n == len(positions)):
            print(f"  {n}/{len(positions)} classified")
    return len(positions)


def _no_checkpoint(command: SessionInference[Any, Any, Any], model: Path, *, alone: bool) -> str:
    tag = f"[{command.tag}]"
    return (
        f"{tag} checkpoint not found: {model}\n"
        f"{' ' * len(tag)} train one (`{command.train_command}`) and copy its best.pt here"
        f"{', or pass --model <path>' if alone else ''}."
    )


def _row_head(
    path: Path, track_id: int, snap_index: int, box: Box | None, source: str | None
) -> SnapRow:
    return {
        "track_id": track_id,
        "snap_index": snap_index,
        "image": path.name,
        "has_bbox": box is not None,
        "crop_source": source,
        "box": list(box) if box is not None else None,
    }


def _as_box(value: Any) -> Box | None:
    if value is None:
        return None
    return (int(value[0]), int(value[1]), int(value[2]), int(value[3]))


def _saved_rows(path: Path) -> dict[tuple[int, int], Any] | None:
    """A per-image file's rows by ``(track_id, snap_index)``, or ``None``
    when there is no readable file."""
    data = read_json(path)
    if not isinstance(data, list):
        return None
    return {
        (int(row["track_id"]), int(row["snap_index"])): row
        for row in data
        if isinstance(row, dict) and "track_id" in row and "snap_index" in row
    }


def _same_prediction(a: tuple[object, float] | None, b: tuple[object, float] | None) -> bool:
    if a is None or b is None:
        return a is b
    return a[0] == b[0] and abs(a[1] - b[1]) <= SPOT_CHECK_CONF_TOL


T = TypeVar("T", bound=TopOneClassifier)


class TopOneInference(SessionInference[T, R, V]):
    """The command for a :class:`TopOneClassifier` head: one class and its
    confidence per snap, one voted class per track."""

    classifier: ClassVar[type[TopOneClassifier]]
    #: Name a per-track row's value as a prediction under this key, if set.
    source_field: ClassVar[str | None] = None
    default_conf_threshold: ClassVar[float] = 0.5

    @property
    def field(self) -> str:
        return self.classifier.head

    def load(self, args: argparse.Namespace, device: str) -> T:
        clf = self.classifier(
            args.model,
            device=device,
            pad_frac=args.pad_frac,
            input_size=args.input_size,
            crop_mode=args.crop_mode,
        )
        return clf  # type: ignore[return-value]

    def describe(self, clf: T) -> str:
        return f"{len(clf.class_names)} classes"

    def predict(self, clf: T, image: np.ndarray | None, box: Box | None) -> dict[str, Any]:
        pred = clf.classify(image, box) if image is not None else None
        return {
            self.field: pred[0] if pred else None,
            "conf": round(pred[1], 4) if pred else None,
        }

    def aggregate(self, rows: list[R], conf_threshold: float) -> list[V]:
        tracks = aggregate_top_one(
            rows, conf_threshold, field=self.field, source_field=self.source_field
        )
        return cast("list[V]", tracks)

    def top_one(self, row: R) -> tuple[object, float] | None:
        fields: Mapping[str, Any] = row
        if fields.get(self.field) is None or fields.get("conf") is None:
            return None
        return fields[self.field], float(fields["conf"])

    def summary(
        self,
        by_track: list[V],
        conf_threshold: float,
        n_no_box: int,
        locator: SnapVehicleLocator,
    ) -> str:
        voted = [cast("Mapping[str, Any]", t)[self.field] for t in by_track]
        n_conf = sum(1 for name in voted if name is not None)
        dist: dict[str, int] = defaultdict(int)
        for name in voted:
            if name:
                dist[name] += 1
        return f"{len(by_track)} tracks, {n_conf} confident (>= {conf_threshold}); " + " ".join(
            f"{k}={v}" for k, v in sorted(dist.items(), key=lambda x: -x[1])
        )
