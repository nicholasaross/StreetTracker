"""Vehicle pre-crop wrapper for plate detectors.

Diagnostic study on 2026-05-25 (see docs/history/anpr_tuning.md, "B1
diagnostic") found that the dominant failure mode for the 137 / 387
cars in the soak that yielded no OCR read was **plate-detector miss
on every snap**, with both detectors tried -- never an OCR miss. The plates
were visible to a human eye in the 4K image, but after the detectors'
internal downscale (default `yolo-v9-t-384` resamples 4K -> 384 input)
a 100-px-wide plate becomes ~10 px wide, below the detector's
minimum-object capability.

The fix is a vehicle pre-crop pass: use a coarse vehicle detector
(ultralytics YOLOv8n, COCO classes 2 / 5 / 7 = car / bus / truck) to
find the car bbox in the 4K image, crop with light padding, then run
the underlying plate detector on the crop. The plate now occupies
10-30 % of the detector's input instead of 0.3 %.

Empirical smoke test on a 15-track sample of no-read cars:

  detector variant                          | full image | pre-cropped
  ------------------------------------------|------------|------------
  yolo-v9-t-384 (current production default) | 0  / 15    | (untested)
  yolo-v9-t-640                              | 4  / 15    | 15 / 15
  yolo-v9-s-608                              | 2  / 15    | (untested)
  bespoke YOLOv8 (since retired)            | 0  / 15    | 14 / 15

The wrapper is independent of the underlying detector. It implements
the same ``detect(image) -> PlateDetection | None`` protocol so
:class:`streettracker.analysis.alpr.runner.PipelineRunner` consumes
it unchanged. Bboxes are projected back to original-image coordinates
so the downstream OCR-crop step in the runner still operates on the
original image without modification.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from streettracker.analysis.alpr.base import PlateDetection

if TYPE_CHECKING:
    import numpy as np

    from streettracker.analysis.alpr.fullframe import Box

# COCO classes that count as a vehicle for pre-crop purposes.
# 2 = car, 5 = bus, 7 = truck. Bicycle (1) and motorcycle (3) excluded
# -- their bboxes are too small/skinny for plate detection to benefit.
_VEHICLE_COCO_CLASSES = (2, 5, 7)


class PreCropDetector:
    """Wrap a plate detector with a vehicle pre-crop step.

    Lazy-loads the underlying ultralytics YOLO model on first
    ``detect()`` call so importing this module is cheap. Falls back
    to running the underlying plate detector on the full image if
    no vehicle is detected.

    ``pad_frac`` controls how much padding (as a fraction of the
    bbox side length) is added around the vehicle bbox before
    cropping. 0.15 gives enough margin for plates that hang slightly
    over the bumper without blowing up the crop size.

    ``pad_max_px`` caps the per-side padding in absolute pixels.
    Matters for wide BotSORT bboxes -- a 300 px-wide near-camera
    bbox does not need 45 px of padding; that just spills into
    neighbouring cars. 30 px is roughly one number-plate width
    at the closest camera distance, which is plenty.

    ``vehicle_conf`` is the YOLO confidence threshold for the
    vehicle stage. Set generously (0.25) since we'd rather over-crop
    than skip a real vehicle and fall back to full-image detection.
    """

    name: str

    def __init__(
        self,
        plate_detector,
        vehicle_model: str | Path = "yolov8n.pt",
        vehicle_conf: float = 0.25,
        pad_frac: float = 0.15,
        pad_max_px: int = 30,
        vehicle_stage_in_hint: bool = False,
    ) -> None:
        self._plate_detector = plate_detector
        self._vehicle_model_spec = str(vehicle_model)
        self._vehicle_conf = vehicle_conf
        self._pad_frac = pad_frac
        self._pad_max_px = pad_max_px
        # When the hint is a motion WINDOW (union of fire-time bboxes over
        # the snap-latency horizon, see snap_assets.resolve_bbox_hint_window)
        # rather than a tight vehicle bbox, run the YOLO vehicle stage
        # INSIDE the hinted region and plate-detect on the tight vehicle
        # crop. The window solves "where is the car at capture time"; the
        # vehicle stage restores the tight-crop resolution the plate
        # detector needs (a 2000-px window downscaled to the detector's
        # 640-px input pushes far plates below its size floor -- the
        # window-only A/B on session_20260530_165958 lost 15 pp of R->L
        # detections to exactly this).
        self._vehicle_stage_in_hint = vehicle_stage_in_hint
        # ultralytics YOLO, lazy-loaded; Any keeps mypy off the deferred import.
        self._yolo: Any = None
        self.name = f"precrop-{getattr(plate_detector, 'name', 'unknown')}"

    def _ensure_loaded(self) -> None:
        if self._yolo is not None:
            return
        # Deferred import so non-alpr code paths don't pay for ultralytics.
        from ultralytics import YOLO

        self._yolo = YOLO(self._vehicle_model_spec)

    def detect(
        self,
        image: np.ndarray,
        *,
        bbox_hint: tuple[int, int, int, int] | None = None,
        vehicles: list[Box] | None = None,
    ) -> PlateDetection | None:
        """Detect a plate.

        If ``bbox_hint`` is provided (typically piped from the
        :attr:`TrackRecord.main_snap_bboxes` scaled into 4K coords by
        the CLI), the YOLO vehicle-detection step is skipped entirely
        and the plate detector runs directly on the hint's crop. This
        eliminates parked-car aliasing -- the wrapper targets the
        exact BotSORT-tracked vehicle instead of whichever vehicle
        happens to be largest in the frame.

        When ``bbox_hint`` is None, falls back to the
        largest-vehicle-by-area heuristic. Useful for sessions
        recorded before the runtime started persisting per-snap
        bboxes (older data) and for one-off images that aren't from
        a tracked session.

        ``vehicles`` is ignored: this wrapper looks for its own.
        """
        import numpy as np

        h, w = image.shape[:2]

        if bbox_hint is not None:
            return self._detect_with_hint(image, bbox_hint, w, h)

        self._ensure_loaded()

        # Vehicle detection. ``verbose=False`` suppresses the per-frame
        # ultralytics stdout banner.
        result = self._yolo.predict(
            image,
            classes=list(_VEHICLE_COCO_CLASSES),
            conf=self._vehicle_conf,
            verbose=False,
        )[0]
        boxes = result.boxes
        if len(boxes) == 0:
            # No vehicle found at all. Fall back to running the plate
            # detector on the full image -- preserves the prior
            # behaviour for ambiguous frames (parked-car-only,
            # partial occlusion, etc.).
            return self._plate_detector.detect(image)

        # Iterate vehicle bboxes from largest to smallest area until we
        # get a plate detection. Most images have one car; this
        # multi-vehicle loop matters for frames with a parked car in
        # the foreground + the tracked car distant.
        xy = boxes.xyxy.cpu().numpy()
        areas = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        order = np.argsort(-areas)
        for i in order:
            x1, y1, x2, y2 = xy[int(i)]
            bw, bh = x2 - x1, y2 - y1
            pad_x = min(bw * self._pad_frac, self._pad_max_px)
            pad_y = min(bh * self._pad_frac, self._pad_max_px)
            cx1 = max(0, int(x1 - pad_x))
            cy1 = max(0, int(y1 - pad_y))
            cx2 = min(w, int(x2 + pad_x))
            cy2 = min(h, int(y2 + pad_y))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = image[cy1:cy2, cx1:cx2]

            det = self._plate_detector.detect(crop)
            if det is None:
                continue

            # Project the plate bbox from crop-relative back into
            # original-image coordinates so PipelineRunner's
            # crop_with_padding (which slices the original) still
            # frames the plate correctly.
            px1, py1, px2, py2 = det.bbox
            return PlateDetection(
                bbox=(px1 + cx1, py1 + cy1, px2 + cx1, py2 + cy1),
                det_confidence=det.det_confidence,
            )

        # All vehicle crops exhausted with no plate found. Final
        # fallback: the full image. Rare in practice but defensible.
        return self._plate_detector.detect(image)

    def _detect_with_hint(
        self,
        image: np.ndarray,
        bbox_hint: tuple[int, int, int, int],
        w: int,
        h: int,
    ) -> PlateDetection | None:
        """Plate-detect on the hinted vehicle bbox.

        The hint comes in already-scaled to the input image's pixel
        coords. Padding is applied as in the YOLO path so the
        detector sees a small margin around the bbox; the plate bbox
        is projected back to original-image coords for the downstream
        OCR crop.
        """
        x1, y1, x2, y2 = bbox_hint
        # Clamp the hint to the image rect before padding so a bbox
        # captured at the sub-stream edge (slightly off-frame) doesn't
        # cause an empty crop.
        x1 = max(0, min(int(x1), w))
        x2 = max(0, min(int(x2), w))
        y1 = max(0, min(int(y1), h))
        y2 = max(0, min(int(y2), h))
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            # Degenerate hint -- fall back to full-image detection.
            return self._plate_detector.detect(image)
        pad_x = min(bw * self._pad_frac, self._pad_max_px)
        pad_y = min(bh * self._pad_frac, self._pad_max_px)
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        if cx2 <= cx1 or cy2 <= cy1:
            return self._plate_detector.detect(image)

        crop = image[cy1:cy2, cx1:cx2]

        if self._vehicle_stage_in_hint:
            det = self._plate_via_vehicle_stage(crop)
            if det is not None:
                px1, py1, px2, py2 = det.bbox
                return PlateDetection(
                    bbox=(px1 + cx1, py1 + cy1, px2 + cx1, py2 + cy1),
                    det_confidence=det.det_confidence,
                )
            # No vehicle (or no plate on any vehicle) inside the window:
            # fall through to plate-detecting the whole hinted region, the
            # window-only behaviour. Covers cars the COCO detector misses.

        det = self._plate_detector.detect(crop)
        if det is None:
            return None
        px1, py1, px2, py2 = det.bbox
        return PlateDetection(
            bbox=(px1 + cx1, py1 + cy1, px2 + cx1, py2 + cy1),
            det_confidence=det.det_confidence,
        )

    def _plate_via_vehicle_stage(self, region: np.ndarray) -> PlateDetection | None:
        """Vehicle-detect inside ``region``, plate-detect on each tight
        vehicle crop (largest first). Returned bbox is region-relative."""
        import numpy as np

        self._ensure_loaded()
        rh, rw = region.shape[:2]
        result = self._yolo.predict(
            region,
            classes=list(_VEHICLE_COCO_CLASSES),
            conf=self._vehicle_conf,
            verbose=False,
        )[0]
        boxes = result.boxes
        if len(boxes) == 0:
            return None
        xy = boxes.xyxy.cpu().numpy()
        areas = (xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])
        for i in np.argsort(-areas):
            x1, y1, x2, y2 = xy[int(i)]
            bw, bh = x2 - x1, y2 - y1
            pad_x = min(bw * self._pad_frac, self._pad_max_px)
            pad_y = min(bh * self._pad_frac, self._pad_max_px)
            tx1 = max(0, int(x1 - pad_x))
            ty1 = max(0, int(y1 - pad_y))
            tx2 = min(rw, int(x2 + pad_x))
            ty2 = min(rh, int(y2 + pad_y))
            if tx2 <= tx1 or ty2 <= ty1:
                continue
            det = self._plate_detector.detect(region[ty1:ty2, tx1:tx2])
            if det is None:
                continue
            px1, py1, px2, py2 = det.bbox
            return PlateDetection(
                bbox=(px1 + tx1, py1 + ty1, px2 + tx1, py2 + ty1),
                det_confidence=det.det_confidence,
            )
        return None
