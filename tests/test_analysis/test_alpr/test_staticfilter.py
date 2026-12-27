"""Tests for the automatic static-plate filter."""

from __future__ import annotations

from streettracker.analysis.alpr.staticfilter import (
    find_static_spots,
    mark_static_suspects,
)

SUB = (896, 512)
IMG = (4480, 2560)  # exact 5x sub-stream so test arithmetic stays simple


def _rec(tid: int, snap: int, bbox: tuple[int, int, int, int] | None, text: str = "") -> dict:
    return {
        "pipeline": "preferred",
        "track_id": tid,
        "snap_index": snap,
        "det_bbox": list(bbox) if bbox else None,
        "ocr_text": text or None,
        "ocr_conf": 0.95 if text else None,
    }


def _car(x: int) -> tuple[int, int, int, int]:
    """A sub-stream car bbox centred at (x, 230); scales to 5x in IMG."""
    return (x - 40, 200, x + 40, 260)


class TestAffineSeeds:
    def test_static_det_while_car_sweeps_is_static(self) -> None:
        # Same det position on two snaps; the car translated 100 sub px
        # (500 img px), so an attached plate was predicted to move ~500.
        records = [
            _rec(7, 1, (1000, 500, 1035, 522), "AB1234"),
            _rec(7, 2, (1002, 501, 1037, 523), "AB1239"),
        ]
        car_index = {(7, 1): _car(300), (7, 2): _car(400)}
        spots, consistent = find_static_spots(records, car_index, SUB, IMG)
        assert len(spots) == 1
        assert spots[0]["source"] == "within_track"
        assert consistent == set()
        n = mark_static_suspects(records, spots, consistent)
        assert n == 2
        assert all(r.get("static_suspect") for r in records)

    def test_plate_moving_with_car_not_static_and_immune(self) -> None:
        # Det translates with the car: affine-consistent, no spot, and
        # the det keys land in the immune set.
        records = [
            _rec(7, 1, (1400, 1050, 1500, 1080), "AB12CDE"),
            _rec(7, 2, (1900, 1050, 2000, 1080), "AB12CDE"),
        ]
        car_index = {(7, 1): _car(300), (7, 2): _car(400)}
        spots, consistent = find_static_spots(records, car_index, SUB, IMG)
        assert spots == []
        assert (7, 1) in consistent and (7, 2) in consistent

    def test_width_and_height_each_have_their_own_scale(self) -> None:
        # Here a picture is 5x as wide as the sub-stream, but 2x as high. The
        # car comes 100 sub px down the road, and its plate 200 px with it.
        records = [
            _rec(7, 1, (1400, 400, 1500, 430), "AB12CDE"),
            _rec(7, 2, (1400, 600, 1500, 630), "AB12CDE"),
        ]
        car_index = {(7, 1): (260, 180, 340, 240), (7, 2): (260, 280, 340, 340)}
        spots, consistent = find_static_spots(records, car_index, SUB, (4480, 1024))
        assert (spots, consistent) == ([], {(7, 1), (7, 2)})

    def test_two_plates_that_stayed_put_apart_make_no_spot(self) -> None:
        # 60 px apart while the car went 500: neither went with it, but they
        # are too far apart to be one parked car's plate.
        records = [
            _rec(7, 1, (1000, 500, 1035, 522), "AB1234"),
            _rec(7, 2, (1060, 500, 1095, 522), "AB1239"),
        ]
        car_index = {(7, 1): _car(300), (7, 2): _car(400)}
        spots, consistent = find_static_spots(records, car_index, SUB, IMG)
        assert (spots, consistent) == ([], set())

    def test_vanishing_zone_recession_is_ambiguous_not_static(self) -> None:
        # Receding car near the vanishing point: bbox centre moves but
        # the far edge -- where the plate is -- barely does. Predicted
        # plate motion is tiny, so the pair must be treated as unknown,
        # NOT static (this was the failure mode of a naive
        # car-moved/plate-didn't rule).
        records = [
            _rec(7, 1, (2850, 1490, 2920, 1512), "AB12CDE"),
            _rec(7, 2, (2848, 1491, 2916, 1512), "AB12CDE"),
        ]
        # sub boxes: right edge (x2) nearly fixed at the vanishing side,
        # left edge advancing => centre moves ~15 sub px, far edge ~2.
        car_index = {(7, 1): (500, 280, 584, 330), (7, 2): (530, 282, 583, 328)}
        spots, _ = find_static_spots(records, car_index, SUB, IMG)
        assert spots == []

    def test_missing_car_position_is_conservative(self) -> None:
        records = [
            _rec(7, 1, (1000, 500, 1035, 522), "AB1234"),
            _rec(7, 2, (1002, 501, 1037, 523), "AB1239"),
        ]
        spots, _ = find_static_spots(records, {}, SUB, IMG)
        assert spots == []

    def test_a_snap_without_a_car_position_is_left_out(self) -> None:
        # The first and last snaps show that the plate stays put. Nobody
        # knows where the car was on the one between them.
        records = [
            _rec(7, 1, (1000, 500, 1035, 522), "AB1234"),
            _rec(7, 2, (1001, 500, 1036, 522), "AB1235"),
            _rec(7, 3, (1002, 501, 1037, 523), "AB1239"),
        ]
        car_index = {(7, 1): _car(300), (7, 3): _car(400)}
        spots, consistent = find_static_spots(records, car_index, SUB, IMG)
        assert consistent == set()
        assert spots == [
            {
                "cx": 1018.5,
                "cy": 511.5,
                "n_dets": 2,
                "n_tracks": 1,
                "width_px": 35.0,
                "source": "within_track",
                "texts": ["AB1234", "AB1239"],
            }
        ]

    def test_missing_sizes_skips_affine(self) -> None:
        records = [
            _rec(7, 1, (1000, 500, 1035, 522), "AB1234"),
            _rec(7, 2, (1002, 501, 1037, 523), "AB1239"),
        ]
        car_index = {(7, 1): _car(300), (7, 2): _car(400)}
        spots, _ = find_static_spots(records, car_index, None, None)
        assert spots == []


class TestCrossTrackSpots:
    def test_many_tracks_same_spot_same_size_is_static(self) -> None:
        # Eight distinct single-snap tracks all "detect" a 33px plate
        # at one fixed position (the parked-car signature).
        records = [
            _rec(t, 1, (2239 + (t % 3), 332, 2272 + (t % 3), 354), f"E4157{t}") for t in range(1, 9)
        ]
        spots, consistent = find_static_spots(records, {}, SUB, IMG)
        assert len(spots) == 1
        assert spots[0]["source"] == "cross_track"
        assert mark_static_suspects(records, spots, consistent) == 8

    def test_a_plate_on_the_edge_of_two_cells_is_one_spot(self) -> None:
        # Centres at 2266 and 2270 px fall on both sides of a grid line
        # (81 cells of 28 px), so both cells find the same eight tracks.
        records = [
            _rec(t, 1, (2250 + 4 * (t % 2), 332, 2282 + 4 * (t % 2), 354), "E41570")
            for t in range(1, 9)
        ]
        spots, _ = find_static_spots(records, {}, SUB, IMG)
        assert [(s["cx"], s["n_dets"], s["n_tracks"]) for s in spots] == [(2268.0, 8, 8)]

    def test_the_busiest_spot_comes_first(self) -> None:
        quiet = [_rec(t, 1, (600, 900, 633, 922), "E41571") for t in range(1, 9)]
        busy = [_rec(t, 2, (2239, 332, 2272, 354), "E41572") for t in range(1, 11)]
        spots, _ = find_static_spots(quiet + busy, {}, SUB, IMG)
        assert [(s["n_dets"], s["texts"]) for s in spots] == [(10, ["E41572"]), (8, ["E41571"])]

    def test_inconsistent_widths_not_static(self) -> None:
        # Same position but varying box widths -- fails the width-
        # consistency gate (not one physical object).
        records = [_rec(t, 1, (2200, 330, 2200 + 35 + 18 * t, 352), str(t)) for t in range(1, 9)]
        spots, _ = find_static_spots(records, {}, SUB, IMG)
        assert spots == []

    def test_few_tracks_not_static(self) -> None:
        records = [_rec(t, 1, (2239, 332, 2272, 354), f"E4157{t}") for t in range(1, 5)]
        spots, _ = find_static_spots(records, {}, SUB, IMG)
        assert spots == []


class TestMarking:
    def _spot_records(self) -> list[dict]:
        return [
            _rec(t, 1, (2239 + (t % 3), 332, 2272 + (t % 3), 354), f"E4157{t}") for t in range(1, 9)
        ]

    def test_no_detection_records_never_marked(self) -> None:
        records = self._spot_records() + [_rec(99, 1, None)]
        spots, consistent = find_static_spots(records, {}, SUB, IMG)
        mark_static_suspects(records, spots, consistent)
        assert "static_suspect" not in records[-1]

    def test_far_detection_not_marked(self) -> None:
        records = self._spot_records()
        far = _rec(99, 1, (900, 1500, 1010, 1533), "GL63OWM")
        records.append(far)
        spots, consistent = find_static_spots(records, {}, SUB, IMG)
        mark_static_suspects(records, spots, consistent)
        assert "static_suspect" not in far

    def test_consistent_det_inside_spot_is_immune(self) -> None:
        # A moving car's plate passes through the parked spot's pixels;
        # its det is affine-consistent with its own track and must not
        # be suppressed.
        records = self._spot_records()
        passing = [
            _rec(50, 1, (2240, 333, 2340, 363), "GL63OWM"),
            _rec(50, 2, (2740, 333, 2840, 363), "GL63OWM"),
        ]
        records += passing
        car_index = {(50, 1): _car(448), (50, 2): _car(548)}
        spots, consistent = find_static_spots(records, car_index, SUB, IMG)
        mark_static_suspects(records, spots, consistent)
        assert "static_suspect" not in passing[0]
        assert "static_suspect" not in passing[1]

    def test_no_spots_no_marks(self) -> None:
        records = [_rec(1, 1, (100, 100, 200, 130), "AB12CDE")]
        assert mark_static_suspects(records, [], set()) == 0


class TestBottomRetryReads:
    """Reads from the fullframe bottom-centre retry are checked against the
    spots but never create them."""

    def test_retry_reads_do_not_create_spots(self) -> None:
        records = TestMarking()._spot_records()
        for r in records:
            r["bottom_retry"] = True
        spots, _ = find_static_spots(records, {}, SUB, IMG)
        assert spots == []

    def test_retry_read_on_a_spot_is_marked(self) -> None:
        records = TestMarking()._spot_records()
        retry = _rec(99, 1, (2240, 332, 2273, 354), "E41579")
        retry["bottom_retry"] = True
        records.append(retry)
        spots, consistent = find_static_spots(records, {}, SUB, IMG)
        assert len(spots) == 1
        mark_static_suspects(records, spots, consistent)
        assert retry.get("static_suspect") is True


class TestRollupExclusion:
    def test_rollup_skips_static_suspects(self) -> None:
        from streettracker.cli.alpr_run import _rollup_by_track

        records = [
            # a genuine moving read
            {
                "pipeline": "preferred",
                "track_id": 5,
                "snap_index": 1,
                "image": "vehicle_5_main_1.jpg",
                "ocr_text": "GL63OWM",
                "ocr_conf": 0.91,
                "det_conf": 0.9,
                "canonical_uk_shape": True,
            },
            # a higher-conf parked-car read on the same track -- would
            # win best-of-N if not excluded
            {
                "pipeline": "preferred",
                "track_id": 5,
                "snap_index": 2,
                "image": "vehicle_5_main_2.jpg",
                "ocr_text": "FD61PVX",
                "ocr_conf": 0.99,
                "det_conf": 0.95,
                "canonical_uk_shape": True,
                "static_suspect": True,
            },
        ]
        rollup = _rollup_by_track(records)
        (track,) = rollup["tracks"]
        assert track["best_preferred"]["ocr_text"] == "GL63OWM"
