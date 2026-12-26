"""Shared types and helpers for ALPR pipelines.

Pipelines conform to the ``Pipeline`` protocol: ``name`` + ``run(image_path,
track_id, snap_index, class_name, crop_out_dir)``. The runner treats them
uniformly so adding a third pipeline is one file.

Ported from NanoTracker's ``alpr/pipelines/base.py``.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from streettracker.common.fileio import require_json

if TYPE_CHECKING:
    import numpy as np

# How fast-plate-ocr reads' ``ocr_conf`` is computed: the probability of
# the least certain decoded character. Stamped into
# ``<session>_static_plates.json`` so a session's ALPR output says which
# confidence it carries; sessions without the stamp predate the
# 2026-09-28 fix and need ``alpr-rescore``.
OCR_CONF_METHOD = "min_char"

# The plate-read confidence threshold of the plain ``conf`` gate. The gate
# itself (conf, or the combined agreement/support gate of 2026-10-04) lives
# in ``analysis.alpr.gate``; this threshold is one of its settings. A read
# whose ``ocr_conf`` is at least this counts as a plate under ``conf``.
# Used by dvsa-label (which plates get looked up and label tracks),
# vehicles + the showcase (plate identity), alpr-rescore's summary and the
# stats page's fastest-car plates. 0.9 is
# carried over from the pre-2026-09-28 always-~1.0 score, not chosen for
# the current one: calibrate with .claude/ocr_conf_calibration.py and set
# the result in ``configs/alpr.json`` as ``{"plate_conf_threshold": X}``.
DEFAULT_PLATE_CONF_THRESHOLD = 0.9
# Read at call time (not bound as a default argument) so tests can point
# it away from a real per-install file.
PLATE_CONF_CONFIG = Path("configs/alpr.json")
_PLATE_CONF_KEY = "plate_conf_threshold"
# The combined gate's settings (``analysis.alpr.gate``) share the file.
_GATE_KEYS = ("plate_gate", "supported_conf_threshold", "min_support")


def _valid_threshold(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 < value <= 1.0:
        raise ValueError(f"{where}: plate confidence threshold must be in (0, 1], got {value!r}")
    return float(value)


def resolve_plate_conf_threshold(override: float | None = None) -> tuple[float, str]:
    """The plate-read confidence gate and where it came from.

    Precedence: ``override`` (a command-line flag), then
    ``plate_conf_threshold`` in ``configs/alpr.json``, then
    :data:`DEFAULT_PLATE_CONF_THRESHOLD`. Returns ``(threshold, source)``,
    the source being ``"command line"``, the config path, or
    ``"default"``. A config file that exists but can't be used raises
    ``ValueError``: silently falling back to the default would quietly
    undo a calibration. Keys starting with ``_`` are comments.
    """
    if override is not None:
        return _valid_threshold(override, "command line"), "command line"
    path = PLATE_CONF_CONFIG
    if not path.is_file():
        return DEFAULT_PLATE_CONF_THRESHOLD, "default"
    try:
        cfg = require_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: unreadable ({exc})") from exc
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a JSON object")
    allowed = {_PLATE_CONF_KEY, *_GATE_KEYS}
    unknown = sorted(k for k in cfg if k not in allowed and not k.startswith("_"))
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {unknown}; expected some of {sorted(allowed)}")
    if _PLATE_CONF_KEY not in cfg:
        return DEFAULT_PLATE_CONF_THRESHOLD, "default"
    return _valid_threshold(cfg[_PLATE_CONF_KEY], str(path)), str(path)


def plate_conf_threshold(override: float | None = None) -> float:
    """:func:`resolve_plate_conf_threshold` without the source."""
    return resolve_plate_conf_threshold(override)[0]


SNAP_FILENAME_RE = re.compile(r"^(?P<cls>person|vehicle)_(?P<tid>\d+)_main_(?P<n>\d+)\.jpg$")


@dataclass(slots=True)
class PlateDetection:
    bbox: tuple[int, int, int, int]
    det_confidence: float
    # Found by the fullframe crop path's bottom-centre retry (a vehicle
    # whose box centre is off the road). Persisted so the static-plate
    # filter can check these reads without learning spots from them.
    bottom_retry: bool = False


@dataclass(slots=True)
class PlateRead:
    text: str
    ocr_confidence: float
    raw_text: str
    # Per-character probabilities of ``raw_text`` (fast-plate-ocr only;
    # ``None`` for recognizers that don't expose them). ``ocr_confidence``
    # is their min; persisting them lets a different aggregate be
    # computed later without re-running the OCR.
    char_probs: list[float] | None = None


@dataclass(slots=True)
class PlateResult:
    image_path: str
    image_name: str
    track_id: int
    snap_index: int
    class_name: str
    pipeline: str
    detection: PlateDetection | None
    read: PlateRead | None
    crop_path: str | None
    # Time spent on this snap: masking, finding the plate and reading it. It
    # includes opening the picture only when the caller passed a path alone;
    # ``alpr-run`` hands over pictures it has already opened (since 2026-12-25).
    # Before the same date's fix, every snap without a plate recorded 0.
    pipeline_ms: float
    error: str | None = None

    def to_json(self) -> dict:
        # Deferred so the alpr.base module stays importable in unit
        # tests that don't pull the dvsa client's requests dep transitively.
        from streettracker.analysis.dvsa import is_canonical_uk_plate

        ocr_text = self.read.text if self.read else None
        out = {
            "image": self.image_name,
            "image_path": self.image_path,
            "track_id": self.track_id,
            "snap_index": self.snap_index,
            "class_name": self.class_name,
            "pipeline": self.pipeline,
            "det_bbox": list(self.detection.bbox) if self.detection else None,
            "det_conf": self.detection.det_confidence if self.detection else None,
            "ocr_text": ocr_text,
            "ocr_raw": self.read.raw_text if self.read else None,
            "ocr_conf": self.read.ocr_confidence if self.read else None,
            "ocr_char_probs": self.read.char_probs if self.read else None,
            # Annotation only -- doesn't filter or alter `ocr_text`.
            # Downstream consumers (vehicles.py, dvsa-label) read this
            # to skip OCR garbage without each one re-running the regex.
            # (The 2026-05-29 threshold-curve finding that the conf
            # score "isn't informative below 0.95" was an artifact of
            # the max-over-slots confidence bug fixed 2026-09-28; see
            # preferred._unpack_ocr_output.)
            "canonical_uk_shape": (is_canonical_uk_plate(ocr_text) if ocr_text else None),
            "crop_path": self.crop_path,
            "pipeline_ms": self.pipeline_ms,
            "error": self.error,
        }
        # Present only when set, like ``static_suspect``.
        if self.detection is not None and self.detection.bottom_retry:
            out["bottom_retry"] = True
        return out


@runtime_checkable
class Pipeline(Protocol):
    name: str

    def run(
        self,
        image_path: Path,
        track_id: int,
        snap_index: int,
        class_name: str,
        crop_out_dir: Path,
    ) -> PlateResult: ...


def parse_snap_filename(name: str) -> tuple[str, int, int] | None:
    """Return ``(class_name, track_id, snap_index)`` for a ``_main_*.jpg``
    filename, or ``None`` if the name doesn't match the schema."""
    m = SNAP_FILENAME_RE.match(name)
    if not m:
        return None
    return m.group("cls"), int(m.group("tid")), int(m.group("n"))


def saved_plate_crop(record: dict[str, Any], session_dir: Path) -> Path | None:
    """The plate crop ``alpr-run`` saved for a read, or ``None`` if it's gone.

    ``alpr_crops/<pipeline>/<image>`` in the session's folder, which holds
    after the session has moved, else the path recorded with the read."""
    name, pipeline = record.get("image"), record.get("pipeline")
    if name and pipeline:
        own = session_dir / "alpr_crops" / str(pipeline) / str(name)
        if own.is_file():
            return own
    if record.get("crop_path"):
        recorded = Path(str(record["crop_path"]).replace("\\", "/"))
        if recorded.is_file():
            return recorded
    return None


_ALNUM_RE = re.compile(r"[^A-Z0-9]")
_LABEL_CHARS_RE = re.compile(r"[^A-Z0-9.]")

# A '.' in a label is a single-character wildcard (matches any one OCR
# char) — useful when the human labeller can read some characters of the
# plate but not all.
LABEL_WILDCARD = "."


def normalize_plate_text(raw: str) -> str:
    """User-visible canonical form: uppercase, alnum only. Preserves the
    I/O/1/0 distinctions a reader actually sees."""
    if not raw:
        return ""
    return _ALNUM_RE.sub("", raw.upper())


def normalize_label_text(raw: str) -> str:
    """Like ``normalize_plate_text`` but keeps ``.`` as a single-char
    wildcard for label strings."""
    if not raw:
        return ""
    return _LABEL_CHARS_RE.sub("", raw.upper())


# OCR character confusions worth collapsing for *scoring only* (not
# user-visible text). Both directions get the same canonical form so
# 'O' and '0' compare equal; we pick the digit / letter that is more
# common on real plates.
_SCORING_CANON_MAP = str.maketrans(
    {
        "O": "0",
        "I": "1",
        "Z": "2",
        "S": "5",
        "B": "8",
    }
)


def canonical_for_scoring(text: str) -> str:
    """Aggressive normalization used only by the score CLI.

    Collapses common OCR confusions (O↔0, I↔1, Z↔2, S↔5, B↔8) so a real
    plate 'B8K2' and an OCR output '8BK2' canonicalize close enough that
    Levenshtein-compares fairly. Never use this for user-facing text.
    """
    return normalize_plate_text(text).translate(_SCORING_CANON_MAP)


def canonical_translate(text: str) -> str:
    """Apply the OCR-confusion collapse without stripping non-alnum.

    Use for label strings that may carry ``.`` wildcards — preserves
    them for downstream wildcard matching.
    """
    return text.translate(_SCORING_CANON_MAP)


def crop_with_padding(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad_frac: float = 0.10,
) -> np.ndarray:
    """Crop image to ``bbox``, padded by ``pad_frac`` of the bbox side
    length and clamped to image bounds."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    px = int(round(bw * pad_frac))
    py = int(round(bh * pad_frac))
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    return image[cy1:cy2, cx1:cx2]


class Timer:
    """Wallclock context manager. ``with Timer() as t: ...; t.ms``.

    ``ms`` is the time so far while the block runs, so an early return inside
    it reads a true figure, and the block's whole time once it has ended."""

    __slots__ = ("_t0", "_t1")

    def __enter__(self) -> Timer:
        self._t0 = time.perf_counter()
        self._t1: float | None = None
        return self

    def __exit__(self, *exc: object) -> None:
        self._t1 = time.perf_counter()

    @property
    def ms(self) -> float:
        end = time.perf_counter() if self._t1 is None else self._t1
        return (end - self._t0) * 1000.0
