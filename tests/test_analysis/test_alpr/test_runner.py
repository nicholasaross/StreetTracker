"""PipelineRunner: stub detector + recognizer so we don't need the plate models.

Covers the imread / detect-miss / detect+recognize / crop-save / error paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from streettracker.analysis.alpr.base import PlateDetection, PlateRead
from streettracker.analysis.alpr.runner import PipelineRunner

cv2 = pytest.importorskip("cv2")


class _FakeDetector:
    name = "fake-det"

    def __init__(self, detection: PlateDetection | None) -> None:
        self._d = detection
        self.last_bbox_hint: tuple[int, int, int, int] | None = None
        self.last_vehicles: list | None = None

    def detect(self, image, *, bbox_hint=None, vehicles=None):  # noqa: ANN001 — runtime test stub
        self.last_bbox_hint = bbox_hint
        self.last_vehicles = vehicles
        return self._d


class _FakeRecognizer:
    name = "fake-ocr"

    def __init__(self, read: PlateRead | None) -> None:
        self._r = read

    def recognize(self, crop_bgr):  # noqa: ANN001
        return self._r


class _ExplodingDetector:
    name = "boom-det"

    def detect(self, image, *, bbox_hint=None, vehicles=None):  # noqa: ANN001
        del bbox_hint, vehicles
        raise RuntimeError("kaboom")


@pytest.fixture
def vehicle_snap(tmp_path: Path) -> Path:
    """A 200x200 BGR JPEG on disk — stands in for a real main snap."""
    p = tmp_path / "vehicle_1_main_1.jpg"
    img = np.full((200, 200, 3), 64, dtype=np.uint8)
    img[80:120, 40:160] = (200, 200, 200)  # fake "plate" stripe
    cv2.imwrite(str(p), img)
    return p


def test_run_imread_failure_records_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jpg"
    runner = PipelineRunner("fake", _FakeDetector(detection=None), _FakeRecognizer(read=None))
    res = runner.run(
        image_path=missing,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    assert res.error == "imread_failed"
    assert res.detection is None
    assert res.crop_path is None


def test_run_no_detection_returns_no_error(vehicle_snap: Path, tmp_path: Path) -> None:
    runner = PipelineRunner("fake", _FakeDetector(detection=None), _FakeRecognizer(read=None))
    res = runner.run(
        image_path=vehicle_snap,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    assert res.error is None
    assert res.detection is None
    assert res.read is None
    # This return is inside the timed block; it used to record 0.
    assert res.pipeline_ms > 0


def test_run_detection_and_read_persists_crop(vehicle_snap: Path, tmp_path: Path) -> None:
    det = PlateDetection(bbox=(40, 80, 160, 120), det_confidence=0.92)
    read = PlateRead(text="ABC123", ocr_confidence=0.88, raw_text="ABC 123")
    crops = tmp_path / "crops"
    runner = PipelineRunner("fake", _FakeDetector(det), _FakeRecognizer(read))
    res = runner.run(
        image_path=vehicle_snap,
        track_id=42,
        snap_index=2,
        class_name="vehicle",
        crop_out_dir=crops,
    )
    assert res.error is None
    assert res.detection is det
    assert res.read is read
    assert res.crop_path is not None
    crop_file = Path(res.crop_path)
    assert crop_file.exists()
    # Crop landed under the named pipeline subdir
    assert crop_file.parent == crops
    # And the file is a valid JPEG (cv2 can re-read it)
    re_read = cv2.imread(str(crop_file))
    assert re_read is not None and re_read.size > 0


def test_run_detector_exception_surfaces_into_error_field(
    vehicle_snap: Path, tmp_path: Path
) -> None:
    runner = PipelineRunner("boom", _ExplodingDetector(), _FakeRecognizer(read=None))
    res = runner.run(
        image_path=vehicle_snap,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    assert res.error is not None
    assert "RuntimeError" in res.error
    assert "kaboom" in res.error
    assert res.pipeline_ms > 0


class _ExplodingRecognizer:
    name = "boom-ocr"

    def recognize(self, crop_bgr):  # noqa: ANN001
        raise RuntimeError("kaboom")


def test_a_plate_that_cannot_be_read_leaves_only_the_error(
    vehicle_snap: Path, tmp_path: Path
) -> None:
    found = PlateDetection(bbox=(40, 80, 160, 120), det_confidence=0.9)
    runner = PipelineRunner("boom", _FakeDetector(detection=found), _ExplodingRecognizer())
    res = runner.run(
        image_path=vehicle_snap,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    assert res.error == "RuntimeError: kaboom"
    assert (res.detection, res.crop_path, res.read) == (None, None, None)


def test_run_ghost_rects_zero_image_before_detect(tmp_path: Path) -> None:
    """ghost_rects zero-fills the image rect before the detector sees
    it. Verified by giving the detector a stub that records the
    pixel value at a point inside the mask: if the mask is applied,
    the pixel reads as 0; otherwise it carries the original fill
    value. Mask coords are interpreted in the source_size coord
    system and scaled to the actual image dimensions."""
    # 384x216 image filled with 200 (so a 0-masked region is clearly
    # distinguishable). Save as JPEG and let cv2 re-read it.
    p = tmp_path / "vehicle_1_main_1.jpg"
    img = np.full((216, 384, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(p), img)

    seen_pixel: dict[str, int] = {}

    class _PeekDetector:
        name = "peek"

        def detect(self, image, *, bbox_hint=None, vehicles=None):  # noqa: ANN001
            del bbox_hint, vehicles
            # Mask rect at source_size [3840, 2160] is [750, 700,
            # 960, 860]; scaled to 384x216 (sx=sy=0.1) it becomes
            # [75, 70, 96, 86]. (78, 85) is inside that rect.
            seen_pixel["centre"] = int(image[78, 85, 0])
            return None

    runner = PipelineRunner("fake", _PeekDetector(), _FakeRecognizer(read=None))
    runner.run(
        image_path=p,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
        ghost_rects=[(750, 700, 960, 860)],
        ghost_source_size=(3840, 2160),
    )

    assert seen_pixel["centre"] == 0


def test_run_ghost_rects_without_source_size_uses_raw_coords(
    tmp_path: Path,
) -> None:
    """When ghost_source_size is None, rects are applied at raw pixel
    coords (no scaling)."""
    p = tmp_path / "vehicle_1_main_1.jpg"
    img = np.full((216, 384, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(p), img)

    seen_pixel: dict[str, int] = {}

    class _PeekDetector:
        name = "peek"

        def detect(self, image, *, bbox_hint=None, vehicles=None):  # noqa: ANN001
            del bbox_hint, vehicles
            # Rect (50, 50, 150, 100) in raw pixel coords; (75, 75)
            # is inside.
            seen_pixel["centre"] = int(image[75, 75, 0])
            return None

    runner = PipelineRunner("fake", _PeekDetector(), _FakeRecognizer(read=None))
    runner.run(
        image_path=p,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
        ghost_rects=[(50, 50, 150, 100)],
        ghost_source_size=None,
    )

    assert seen_pixel["centre"] == 0


def test_to_json_round_trip_has_expected_fields(vehicle_snap: Path, tmp_path: Path) -> None:
    det = PlateDetection(bbox=(40, 80, 160, 120), det_confidence=0.92)
    read = PlateRead(text="AB12CDE", ocr_confidence=0.88, raw_text="AB12 CDE")
    runner = PipelineRunner("fake", _FakeDetector(det), _FakeRecognizer(read))
    res = runner.run(
        image_path=vehicle_snap,
        track_id=42,
        snap_index=2,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    j = res.to_json()
    assert j["image"] == "vehicle_1_main_1.jpg"
    assert j["pipeline"] == "fake"
    assert j["det_bbox"] == [40, 80, 160, 120]
    assert j["ocr_text"] == "AB12CDE"
    assert j["ocr_raw"] == "AB12 CDE"
    assert j["error"] is None
    # "AB12CDE" matches the 2001+ current scheme -- canonical.
    assert j["canonical_uk_shape"] is True


def test_to_json_marks_canonical_shape_false_for_ocr_garbage(
    vehicle_snap: Path, tmp_path: Path
) -> None:
    """Per the 2026-05-29 threshold curve, the OCR conf is flat below
    0.95 -- the model is overconfident on strings that don't match any
    UK plate shape. The annotation lets downstream consumers filter
    them without re-running the regex on the producer's output."""
    det = PlateDetection(bbox=(40, 80, 160, 120), det_confidence=0.92)
    read = PlateRead(text="1157WHT", ocr_confidence=0.99, raw_text="1157WHT")
    runner = PipelineRunner("fake", _FakeDetector(det), _FakeRecognizer(read))
    res = runner.run(
        image_path=vehicle_snap,
        track_id=42,
        snap_index=2,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    j = res.to_json()
    assert j["ocr_text"] == "1157WHT"
    # OCR confidence is 0.99 but the shape is wrong -- the annotation
    # is the more reliable signal of "real plate or not".
    assert j["canonical_uk_shape"] is False


def test_to_json_canonical_shape_is_none_when_no_read(vehicle_snap: Path, tmp_path: Path) -> None:
    """If the OCR step didn't fire (no detection, or recognizer
    returned None), there's no plate string to validate -- the
    annotation must be ``None``, not ``False``, so consumers can
    distinguish 'no read' from 'garbage read'."""
    det = PlateDetection(bbox=(40, 80, 160, 120), det_confidence=0.92)
    runner = PipelineRunner("fake", _FakeDetector(det), _FakeRecognizer(None))
    res = runner.run(
        image_path=vehicle_snap,
        track_id=42,
        snap_index=2,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    j = res.to_json()
    assert j["ocr_text"] is None
    assert j["canonical_uk_shape"] is None


class _CropCapturingRecognizer:
    """Records the crop ndarray it was handed so a test can assert on
    its dimensions."""

    name = "crop-capture"

    def __init__(self) -> None:
        self.last_crop = None

    def recognize(self, crop_bgr):  # noqa: ANN001
        self.last_crop = crop_bgr
        return PlateRead(text="AB12CDE", ocr_confidence=0.9, raw_text="AB12CDE")


def test_plate_pad_frac_controls_ocr_crop_size(vehicle_snap: Path, tmp_path: Path) -> None:
    """The 2026-05-30 garbage analysis traced 74% of misreads to a
    clipped edge character. --plate-pad-frac widens the OCR crop; a
    larger pad must yield a strictly larger crop fed to the recognizer
    (until it saturates at the image bounds)."""
    # Plate bbox well inside the 200x200 image so padding has room to grow.
    det = PlateDetection(bbox=(80, 90, 120, 110), det_confidence=0.9)

    tight_rec = _CropCapturingRecognizer()
    PipelineRunner("tight", _FakeDetector(det), tight_rec, plate_pad_frac=0.10).run(
        image_path=vehicle_snap,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "c1",
    )

    wide_rec = _CropCapturingRecognizer()
    PipelineRunner("wide", _FakeDetector(det), wide_rec, plate_pad_frac=0.30).run(
        image_path=vehicle_snap,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "c2",
    )

    th, tw = tight_rec.last_crop.shape[:2]
    wh, ww = wide_rec.last_crop.shape[:2]
    assert wh > th and ww > tw


def test_plate_pad_frac_defaults_to_010(vehicle_snap: Path, tmp_path: Path) -> None:
    """Default preserves the historical behaviour so existing sessions
    re-run identically."""
    det = PlateDetection(bbox=(80, 90, 120, 110), det_confidence=0.9)
    rec = _CropCapturingRecognizer()
    runner = PipelineRunner("default", _FakeDetector(det), rec)
    assert runner._plate_pad_frac == 0.10
    runner.run(
        image_path=vehicle_snap,
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "c",
    )
    # bbox is 40x20; pad 0.10 -> +4px each side x, +2px each side y ->
    # crop is 48 wide x 24 tall.
    ch, cw = rec.last_crop.shape[:2]
    assert (cw, ch) == (48, 24)


def test_run_empty_file_is_imread_failed_even_when_imread_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once Ultralytics is imported, cv2.imread is its wrapper, which raises
    cv2.error on a 0-byte file instead of returning None. The runner must
    still record imread_failed, so alpr-run reports it as an empty file
    rather than a processing ERROR (2026-10-23 power cut)."""
    import cv2

    def _raising_imread(*args: object, **kwargs: object) -> None:
        raise cv2.error("(-215:Assertion failed) !buf.empty() in function 'cv::imdecode_'")

    monkeypatch.setattr(cv2, "imread", _raising_imread)
    empty = tmp_path / "vehicle_28768_main_1.jpg"
    empty.write_bytes(b"")
    runner = PipelineRunner("fake", _FakeDetector(detection=None), _FakeRecognizer(read=None))
    res = runner.run(
        image_path=empty,
        track_id=28768,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
    )
    assert res.error == "imread_failed"


def test_run_reads_the_picture_it_is_given(tmp_path: Path) -> None:
    """alpr-run hands over snaps opened ahead of time. The file is not
    opened again: here there is none."""
    seen: list[np.ndarray] = []

    class _Watching(_FakeDetector):
        def detect(self, image, *, bbox_hint=None, vehicles=None):  # noqa: ANN001
            seen.append(image.copy())
            return None

    picture = np.full((100, 200, 3), 7, dtype=np.uint8)
    runner = PipelineRunner("fake", _Watching(detection=None), _FakeRecognizer(read=None))
    res = runner.run(
        image_path=tmp_path / "vehicle_1_main_1.jpg",
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
        image=picture,
        ghost_rects=[(0, 0, 50, 100)],
    )
    assert res.error is None
    assert seen[0].shape == (100, 200, 3)
    assert (seen[0][:, :50] == 0).all() and (seen[0][:, 50:] == 7).all()


def test_the_vehicles_are_looked_for_before_the_mask_goes_in(tmp_path: Path) -> None:
    """The classifiers crop by the same boxes, and they mask nothing."""
    looked_at: list[tuple[str, int]] = []
    found = [(60.0, 10.0, 120.0, 90.0)]

    def find_vehicles(name: str, image: np.ndarray) -> list:
        looked_at.append((name, int(image.min())))
        return found

    picture = np.full((100, 200, 3), 7, dtype=np.uint8)
    detector = _FakeDetector(detection=None)
    runner = PipelineRunner(
        "fake", detector, _FakeRecognizer(read=None), find_vehicles=find_vehicles
    )
    res = runner.run(
        image_path=tmp_path / "vehicle_1_main_1.jpg",
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
        image=picture,
        ghost_rects=[(0, 0, 50, 100)],
    )
    assert res.error is None
    assert looked_at == [("vehicle_1_main_1.jpg", 7)]  # nothing was blank yet
    assert (picture[:, :50] == 0).all()
    assert detector.last_vehicles is found


def test_a_search_for_vehicles_that_fails_is_that_snaps_error(
    vehicle_snap: Path, tmp_path: Path
) -> None:
    looked_at: list[str] = []

    def find_vehicles(name: str, image: np.ndarray) -> list:
        looked_at.append(name)
        raise RuntimeError("out of memory")

    runner = PipelineRunner(
        "fake", _FakeDetector(None), _FakeRecognizer(None), find_vehicles=find_vehicles
    )
    res = runner.run(vehicle_snap, 1, 1, "vehicle", tmp_path / "crops")
    assert res.error == "RuntimeError: out of memory"
    # A snap that can't be opened has nothing to look at.
    res = runner.run(tmp_path / "gone.jpg", 1, 1, "vehicle", tmp_path / "crops")
    assert res.error == "imread_failed"
    assert looked_at == [vehicle_snap.name]


@pytest.mark.parametrize(
    ("rects", "source_size", "blanked"),
    [
        ([(500, 50, 600, 100)], None, 0),  # right of the picture
        ([(50, 100, 50, 150)], None, 0),  # no width
        ([(-20, -10, 10, 5)], None, 10 * 5),  # half outside: the part inside is blanked
        ([(0, 0, 10, 5), (100, 100, 110, 105)], None, 2 * 10 * 5),
        ([(0, 0, 10, 5)], (0, 0), 10 * 5),  # a size of nothing means no scaling
    ],
)
def test_ghost_rects_at_the_edges(
    tmp_path: Path,
    rects: list[tuple[int, int, int, int]],
    source_size: tuple[int, int] | None,
    blanked: int,
) -> None:
    picture = np.full((216, 384, 3), 200, dtype=np.uint8)
    runner = PipelineRunner("fake", _FakeDetector(detection=None), _FakeRecognizer(read=None))
    res = runner.run(
        image_path=tmp_path / "vehicle_1_main_1.jpg",
        track_id=1,
        snap_index=1,
        class_name="vehicle",
        crop_out_dir=tmp_path / "crops",
        image=picture,
        ghost_rects=rects,
        ghost_source_size=source_size,
    )
    assert res.error is None
    assert int((picture[:, :, 0] == 0).sum()) == blanked


def test_every_result_says_which_picture_it_is_about(vehicle_snap: Path, tmp_path: Path) -> None:
    """The five ways out of ``run`` give the same facts about the picture."""
    det = PlateDetection(bbox=(40, 80, 160, 120), det_confidence=0.92)
    read = PlateRead(text="AB12CDE", ocr_confidence=0.88, raw_text="AB12 CDE")
    outcomes = [
        (_FakeDetector(det), _FakeRecognizer(read), vehicle_snap),
        (_FakeDetector(det), _FakeRecognizer(None), vehicle_snap),
        (_FakeDetector(None), _FakeRecognizer(None), vehicle_snap),
        (_ExplodingDetector(), _FakeRecognizer(None), vehicle_snap),
        (_FakeDetector(None), _FakeRecognizer(None), tmp_path / "vehicle_1_main_1_gone.jpg"),
    ]
    for detector, recognizer, path in outcomes:
        res = PipelineRunner("fake", detector, recognizer).run(
            path, 42, 7, "vehicle", tmp_path / "crops"
        )
        assert (res.image_path, res.image_name) == (str(path), path.name)
        assert (res.track_id, res.snap_index, res.class_name) == (42, 7, "vehicle")
        assert res.pipeline == "fake"
