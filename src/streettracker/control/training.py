"""What there is to train on and what has been trained, read from disk alone.

* **Corpus** — the size + make distribution of the latest UK make-classifier
  crop set under ``runs/``.
* **Model** — metadata of the production classifier
  (``analysis/makemodel/models/makemodel_b0.pt``): backbone, input size,
  validation make@1, and the corpus it was trained on.
* **Training runs** — best val make@1 of each ``runs/uk_make_*`` candidate.

The module is deliberately torch-light — model metadata comes from a tiny
sidecar JSON written at promotion time, falling back to a one-off (cached)
checkpoint read only when no sidecar exists yet.
"""

from __future__ import annotations

import functools
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from streettracker.common.fileio import read_json
from streettracker.control.read_cache import by_mtime

# ----------------------------------------------------------------------
# Training corpus (runs/uk_crops_*)
# ----------------------------------------------------------------------


@dataclass(slots=True)
class CorpusInfo:
    name: str
    path: str
    mtime: float
    n_crops: int
    n_makes: int
    n_cars: int
    per_make_cars: dict[str, int] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def _corpus_from_manifest(d: Path) -> CorpusInfo | None:
    manifest = read_json(d / "manifest.json")
    if not isinstance(manifest, dict):
        return None
    samples = manifest.get("samples") or []
    makes = manifest.get("makes") or []
    cars_by_make: dict[str, set[str]] = defaultdict(set)
    cars: set[str] = set()
    for s in samples:
        if not isinstance(s, dict):
            continue
        mk, car = s.get("make"), s.get("car")
        if mk is not None and car is not None:
            cars_by_make[mk].add(car)
            cars.add(car)
    return CorpusInfo(
        name=d.name,
        path=str(d),
        mtime=d.stat().st_mtime,
        n_crops=len(samples),
        n_makes=len(makes) if makes else len(cars_by_make),
        n_cars=len(cars),
        per_make_cars={m: len(c) for m, c in sorted(cars_by_make.items())},
    )


_CAPPED_CORPUS = re.compile(r"_cap\d+$")


def corpus_info(corpus_dir: Path) -> CorpusInfo | None:
    """One corpus's stats from its manifest, or ``None`` without one."""
    if not (corpus_dir / "manifest.json").is_file():
        return None
    return by_mtime(
        corpus_dir / "manifest.json", "corpus", lambda: _corpus_from_manifest(corpus_dir)
    )


def latest_corpus(runs_dir: Path) -> CorpusInfo | None:
    """The most recently built ``runs/uk_crops_*`` that carries a manifest.

    Capped corpora (``..._capN``, built with a per-car crop cap for an A/B) are
    subsamples of an uncapped build, so they're skipped while an uncapped one
    exists: they would understate the corpus the retrain check measures."""
    if not runs_dir.is_dir():
        return None
    candidates = [
        p for p in runs_dir.glob("uk_crops_*") if p.is_dir() and (p / "manifest.json").is_file()
    ]
    uncapped = [p for p in candidates if not _CAPPED_CORPUS.search(p.name)]
    candidates = uncapped or candidates
    if not candidates:
        return None
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    return by_mtime(newest / "manifest.json", "corpus", lambda: _corpus_from_manifest(newest))


# ----------------------------------------------------------------------
# Production model + training runs
# ----------------------------------------------------------------------


@dataclass(slots=True)
class ModelInfo:
    path: str
    mtime: float
    source: str  # "sidecar" | "checkpoint" | "unavailable"
    arch: str | None = None
    input_size: int | None = None
    n_makes: int | None = None
    val_make_top1: float | None = None
    promoted_at: str | None = None
    # The training run the checkpoint came from (sidecar "source_run", written
    # at promotion), e.g. "uk_make_0929_b6"; None for checkpoint-only reads.
    source_run: str | None = None
    trained_corpus: dict[str, Any] | None = None  # {n_cars, n_makes, n_crops, name}
    # How the model's training crops were made ("hint" | "plate"); None = not
    # recorded, i.e. every model before 2026-09 = the stale-hint crops.
    crop_mode: str | None = None
    size: int | None = None  # file size: with mtime, fingerprints the checkpoint

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_crop_mode(mode: str | None) -> str:
    """Training-crop family: "plate" for plate-anchored / fullframe corpora,
    else "hint" (the legacy stale-bbox crop, incl. unrecorded)."""
    return "plate" if mode in ("plate", "fullframe") else "hint"


def production_model_path() -> Path:
    """Resolve ``makemodel_b0.pt`` from the installed package location."""
    import streettracker.analysis.makemodel as mm

    return Path(mm.__file__).resolve().parent / "models" / "makemodel_b0.pt"


def model_sidecar_path(model_path: Path) -> Path:
    """Sidecar metadata path for a model: ``makemodel_b0.pt`` ->
    ``makemodel_b0.meta.json`` (written by the panel at promotion time)."""
    return model_path.with_suffix(".meta.json")


def _model_from_checkpoint(model_path: Path) -> ModelInfo:
    """One-off torch read of a checkpoint's metadata (no sidecar yet).

    Reads only the small non-tensor keys; memory-maps the file so the big
    state-dict tensors aren't materialised. Any failure (torch missing,
    unreadable file) degrades to ``source="unavailable"`` rather than breaking
    the radiator.
    """
    try:
        import torch

        try:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=True, mmap=True)
        except (TypeError, RuntimeError):
            ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        meta = ckpt.get("metadata", {}) if isinstance(ckpt, dict) else {}
        head_sizes = ckpt.get("head_sizes", {}) if isinstance(ckpt, dict) else {}
        n_makes = head_sizes.get("make")
        if n_makes is None and isinstance(meta.get("make_names"), list):
            n_makes = len(meta["make_names"])
        st = model_path.stat()
        return ModelInfo(
            path=str(model_path),
            mtime=st.st_mtime,
            source="checkpoint",
            arch=ckpt.get("arch") if isinstance(ckpt, dict) else None,
            input_size=meta.get("input_size"),
            n_makes=n_makes,
            val_make_top1=meta.get("val_make_top1"),
            crop_mode=meta.get("crop_mode"),
            size=st.st_size,
        )
    except Exception:
        # The radiator must survive any torch import / IO / format error.
        return ModelInfo(
            path=str(model_path), mtime=model_path.stat().st_mtime, source="unavailable"
        )


def model_info(model_path: Path | None = None, *, allow_torch: bool = True) -> ModelInfo | None:
    """Production-model metadata, sidecar-first then a cached checkpoint read.

    ``allow_torch=False`` skips the checkpoint fallback (used on the eager
    startup path so the first request isn't blocked on a torch import); the
    background rescan fills it in.
    """
    path = model_path or production_model_path()
    if not path.is_file():
        return None

    sidecar = model_sidecar_path(path)
    if sidecar.is_file():
        data = by_mtime(sidecar, "modelsidecar", lambda: read_json(sidecar))
        if isinstance(data, dict):
            st = path.stat()
            return ModelInfo(
                path=str(path),
                mtime=st.st_mtime,
                source="sidecar",
                arch=data.get("arch"),
                input_size=data.get("input_size"),
                n_makes=data.get("n_makes"),
                val_make_top1=data.get("val_make_top1"),
                promoted_at=data.get("promoted_at"),
                source_run=data.get("source_run"),
                trained_corpus=data.get("trained_corpus"),
                crop_mode=data.get("crop_mode"),
                size=st.st_size,
            )

    if not allow_torch:
        return ModelInfo(path=str(path), mtime=path.stat().st_mtime, source="unavailable")
    return by_mtime(path, "modelckpt", lambda: _model_from_checkpoint(path))


@dataclass(slots=True)
class TrainingRunInfo:
    name: str
    path: str
    mtime: float
    best_epoch: int | None
    best_val_make_top1: float | None
    n_makes: int | None
    n_epochs: int
    crop_mode: str = "hint"  # the training corpus's crop mode (legacy = hint)
    crop_pad_frac: float | None = None
    # makemodel-compare's head-to-head report (compare.json), or None.
    compare: dict[str, Any] | None = None
    # The corpus the run trained on, as history.json records it (None on runs
    # from before the trainer wrote it).
    corpus: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compare_summary(path: Path) -> dict[str, Any] | None:
    """The fields of a ``compare.json`` the panel needs (not the per-row
    detail it doesn't render)."""
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("delta"), dict):
        return None
    rows = {r.get("name"): r for r in data.get("rows") or [] if isinstance(r, dict)}
    return {
        "created_at": data.get("created_at"),
        "production": data.get("production"),
        "n_cars": data.get("n_cars"),
        "n_tracks": data.get("n_tracks"),
        "delta": data.get("delta"),
        "candidate_track_acc": (rows.get("candidate") or {}).get("track_acc"),
        "production_track_acc": (rows.get("production") or {}).get("track_acc"),
        "production_clean_track_acc": (rows.get("production_clean_crops") or {}).get("track_acc"),
        "production_clean_crop_delta": data.get("production_clean_crop_delta"),
    }


def _run_from_history(d: Path) -> TrainingRunInfo | None:
    summary = read_json(d / "history.json")
    if not isinstance(summary, dict):
        return None
    makes = summary.get("makes")
    cmp_path = d / "compare.json"
    return TrainingRunInfo(
        name=d.name,
        path=str(d),
        mtime=(d / "history.json").stat().st_mtime,
        best_epoch=summary.get("best_epoch"),
        best_val_make_top1=summary.get("best_val_make_top1"),
        n_makes=len(makes) if isinstance(makes, list) else None,
        n_epochs=len(summary.get("history") or []),
        crop_mode=normalize_crop_mode(summary.get("crop_mode")),
        crop_pad_frac=summary.get("crop_pad_frac"),
        compare=_compare_summary(cmp_path) if cmp_path.is_file() else None,
        corpus=summary.get("corpus") if isinstance(summary.get("corpus"), str) else None,
    )


def training_runs(runs_dir: Path) -> list[TrainingRunInfo]:
    """Summaries of every ``runs/uk_make_*`` with a ``history.json``, newest
    first."""
    if not runs_dir.is_dir():
        return []
    out: list[TrainingRunInfo] = []
    for d in runs_dir.glob("uk_make_*"):
        if not d.is_dir() or not (d / "history.json").is_file():
            continue
        # compare.json lands after history.json: fold its mtime into the tag so
        # a new head-to-head report re-reads the run.
        cmp_path = d / "compare.json"
        cmp_mt = cmp_path.stat().st_mtime_ns if cmp_path.is_file() else 0
        info = by_mtime(
            d / "history.json", f"run:{cmp_mt}", functools.partial(_run_from_history, d)
        )
        if info is not None:
            out.append(info)
    out.sort(key=lambda r: r.mtime, reverse=True)
    return out
