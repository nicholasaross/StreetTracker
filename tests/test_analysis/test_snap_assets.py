"""Shared session-asset helpers: snap discovery, bbox index, scaling.

No torch dependency (these are pure JSON / PIL-header helpers), so they
run on CI. The bbox→snap-coord scaling is the load-bearing bit ALPR and
make/model both rely on to crop the *tracked* vehicle.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from streettracker.analysis import snap_assets
from streettracker.analysis.snap_assets import (
    discover_vehicle_snaps,
    hint_window,
    image_size,
    load_bbox_index,
    load_done_bbox_index,
    load_snap_times,
    read_ahead,
    read_image,
    resolve_bbox_hint,
    resolve_bbox_hint_window,
    scale_bbox,
    snap_rate,
    took_no_vehicle_snaps,
)


def _session(tmp_path: Path) -> Path:
    sess = tmp_path / "session_x"
    sess.mkdir()
    for name in ("vehicle_1_main_1.jpg", "vehicle_1_main_2.jpg", "person_2_main_1.jpg"):
        Image.new("RGB", (400, 300), (10, 10, 10)).save(sess / name)
    sess.joinpath("session_x_data.json").write_text(
        json.dumps(
            [{"track_id": 1, "main_snaps": [1, 2], "main_snap_bboxes": [[64, 36, 128, 108], None]}]
        )
    )
    sess.joinpath("session_x_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    return sess


def test_discover_filters_to_vehicle_snaps(tmp_path: Path) -> None:
    snaps = discover_vehicle_snaps(_session(tmp_path))
    assert [(p.name, t, n, c) for p, t, n, c in snaps] == [
        ("vehicle_1_main_1.jpg", 1, 1, "vehicle"),
        ("vehicle_1_main_2.jpg", 1, 2, "vehicle"),
    ]


@pytest.mark.parametrize(
    ("photographed", "took_none"),
    [
        ([], True),  # nothing passed
        ([("person", [1, 2]), ("vehicle", [])], True),  # a car passed too far off for a snap
        ([("person", [1, 2]), ("vehicle", [1])], False),
    ],
)
def test_the_records_say_whether_a_vehicle_was_photographed(
    tmp_path: Path, photographed: list[tuple[str, list[int]]], took_none: bool
) -> None:
    records = [{"asset_prefix": prefix, "main_snaps": snaps} for prefix, snaps in photographed]
    (tmp_path / f"{tmp_path.name}_data.json").write_text(json.dumps(records))
    assert took_no_vehicle_snaps(tmp_path) is took_none


def test_load_bbox_index_skips_none_and_reads_frame_size(tmp_path: Path) -> None:
    idx, sub = load_bbox_index(_session(tmp_path))
    assert sub == (640, 360)
    assert idx[(1, 1)] == (64, 36, 128, 108)
    assert (1, 2) not in idx  # the None-bbox snap is skipped


def test_resolve_scales_substream_bbox_to_snap_pixels(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    idx, sub = load_bbox_index(sess)
    # snap is 400x300, sub-stream 640x360 -> sx=0.625, sy=0.8333
    hint = resolve_bbox_hint(sess / "vehicle_1_main_1.jpg", 1, 1, idx, sub)
    assert hint == (40, 30, 80, 90)


def test_resolve_returns_none_without_bbox_or_size(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    idx, sub = load_bbox_index(sess)
    # snap 2 has a None bbox -> no hint
    assert resolve_bbox_hint(sess / "vehicle_1_main_2.jpg", 1, 2, idx, sub) is None
    # missing sub-stream size -> can't scale safely
    assert resolve_bbox_hint(sess / "vehicle_1_main_1.jpg", 1, 1, idx, None) is None


def test_load_bbox_index_empty_for_older_session(tmp_path: Path) -> None:
    """A session with no data.json (pre-bbox-capture) yields an empty
    index + None size rather than erroring."""
    sess = tmp_path / "session_old"
    sess.mkdir()
    idx, sub = load_bbox_index(sess)
    assert idx == {}
    assert sub is None


# ----------------------------------------------------------------------
# Motion-aware hint window (snap latency vs fire-time bbox).


def _window_session(tmp_path: Path, bboxes: list) -> tuple[Path, dict, tuple]:
    """Session with one R->L-ish track whose per-snap bboxes march left.
    Snap image is 400x300 against a 400x300 'sub-stream' so scaling is
    identity and the window arithmetic is easy to assert."""
    sess = tmp_path / "session_w"
    sess.mkdir()
    Image.new("RGB", (400, 300), (10, 10, 10)).save(sess / "vehicle_7_main_2.jpg")
    sess.joinpath("session_w_data.json").write_text(
        json.dumps(
            [
                {
                    "track_id": 7,
                    "main_snaps": list(range(1, len(bboxes) + 1)),
                    "main_snap_bboxes": bboxes,
                }
            ]
        )
    )
    sess.joinpath("session_w_meta.json").write_text(json.dumps({"frame_size": [400, 300]}))
    idx, sub = load_bbox_index(sess)
    return sess, idx, sub


def test_window_unions_lookahead_bboxes(tmp_path: Path) -> None:
    """Mid-track: the hint covers everywhere the car was actually
    observed over the next ~1.2s of fires, not just the stale fire-time
    box."""
    # Car moving left, 40px per fire: snaps 1..5.
    bboxes = [[200 - 40 * i, 100, 280 - 40 * i, 140] for i in range(5)]
    sess, idx, sub = _window_session(tmp_path, bboxes)

    hint = resolve_bbox_hint_window(sess / "vehicle_7_main_2.jpg", 7, 2, idx, sub, lookahead=3)

    # Union of snaps 2,3,4,5: x from (200-160)=40 .. (280-40)=240.
    assert hint == (40, 100, 240, 140)


def test_window_lookahead_zero_matches_legacy(tmp_path: Path) -> None:
    bboxes = [[200 - 40 * i, 100, 280 - 40 * i, 140] for i in range(5)]
    sess, idx, sub = _window_session(tmp_path, bboxes)
    img = sess / "vehicle_7_main_2.jpg"

    assert resolve_bbox_hint_window(img, 7, 2, idx, sub, lookahead=0) == resolve_bbox_hint(
        img, 7, 2, idx, sub
    )


def test_window_extrapolates_at_end_of_track(tmp_path: Path) -> None:
    """Last snap of the track (the worst case: car leaving the band at
    speed, no later fires exist) -- extend along the last observed step."""
    bboxes = [[240, 100, 320, 140], [200, 100, 280, 140]]  # snap 1 -> 2: dx=-40
    sess, idx, sub = _window_session(tmp_path, bboxes)

    hint = resolve_bbox_hint_window(sess / "vehicle_7_main_2.jpg", 7, 2, idx, sub, lookahead=3)

    # base (200..280) unioned with itself shifted by dx*3 = -120.
    assert hint == (80, 100, 280, 140)


def test_window_extrapolation_shift_is_capped(tmp_path: Path) -> None:
    """A BotSORT glitch step (huge bbox jump) must not blow the window
    up to most of the frame -- the shift caps at 2.5 bbox-dims/axis."""
    bboxes = [[3200, 100, 3280, 140], [200, 100, 280, 140]]  # absurd dx=-3000
    sess, idx, sub = _window_session(tmp_path, bboxes)

    hint = resolve_bbox_hint_window(sess / "vehicle_7_main_2.jpg", 7, 2, idx, sub, lookahead=3)

    # bbox width 80 -> max shift 200: window x1 = 200-200 = 0 (not -9000).
    assert hint == (0, 100, 280, 140)


def test_hint_window_is_the_window_before_scaling(tmp_path: Path) -> None:
    """``hint_window`` + ``scale_bbox`` give the hint without opening the
    snap, for a caller that already knows the session's snap size."""
    bboxes = [[200 - 40 * i, 100, 280 - 40 * i, 140] for i in range(5)]
    sess, idx, sub = _window_session(tmp_path, bboxes)
    img = sess / "vehicle_7_main_2.jpg"
    done = {(7, 3): (40, 110, 120, 150)}
    size = image_size(img)
    assert size is not None
    for snap in (1, 2, 3, 5):
        window = hint_window(7, snap, idx, done_index=done)
        assert window is not None
        assert scale_bbox(window, sub, size) == resolve_bbox_hint_window(
            img, 7, snap, idx, sub, done_index=done
        )
    assert hint_window(7, 9, idx) is None
    assert scale_bbox((0, 0, 10, 10), (0, 360), (400, 300)) is None


def test_window_none_without_base_bbox_or_size(tmp_path: Path) -> None:
    bboxes = [[200, 100, 280, 140]]
    sess, idx, sub = _window_session(tmp_path, bboxes)
    img = sess / "vehicle_7_main_2.jpg"

    assert resolve_bbox_hint_window(img, 7, 9, idx, sub, lookahead=3) is None
    assert resolve_bbox_hint_window(img, 7, 1, idx, None, lookahead=3) is None


def test_window_prefers_completion_bbox_when_present(tmp_path: Path) -> None:
    """A completion-time bbox replaces lookahead/extrapolation entirely:
    the window is exactly union(fire bbox, done bbox) -- the car's true
    position in the saved image, no guessing."""
    bboxes = [[200 - 40 * i, 100, 280 - 40 * i, 140] for i in range(5)]
    sess, idx, sub = _window_session(tmp_path, bboxes)
    done = {(7, 2): (40, 110, 120, 150)}

    hint = resolve_bbox_hint_window(
        sess / "vehicle_7_main_2.jpg", 7, 2, idx, sub, lookahead=3, done_index=done
    )

    # snap 2 fire bbox = (160, 100, 240, 140); union with the done bbox
    # -- NOT the lookahead union (which would reach x=40..240 anyway but
    # y stays 100..140; the done bbox extends y to 150).
    assert hint == (40, 100, 240, 150)


def test_window_ignores_done_index_without_entry(tmp_path: Path) -> None:
    """No completion bbox for this snap -> normal lookahead union."""
    bboxes = [[200 - 40 * i, 100, 280 - 40 * i, 140] for i in range(5)]
    sess, idx, sub = _window_session(tmp_path, bboxes)

    hint = resolve_bbox_hint_window(
        sess / "vehicle_7_main_2.jpg",
        7,
        2,
        idx,
        sub,
        lookahead=3,
        done_index={(7, 99): (0, 0, 10, 10)},
    )

    assert hint == (40, 100, 240, 140)  # same as the no-done-index case


def test_load_done_bbox_index_reads_parallel_field(tmp_path: Path) -> None:
    sess = tmp_path / "session_d"
    sess.mkdir()
    sess.joinpath("session_d_data.json").write_text(
        json.dumps(
            [
                {
                    "track_id": 9,
                    "main_snaps": [1, 2],
                    "main_snap_bboxes": [[10, 10, 30, 30], [50, 10, 70, 30]],
                    "main_snap_bboxes_done": [[12, 11, 32, 31], None],
                }
            ]
        )
    )

    done = load_done_bbox_index(sess)

    assert done == {(9, 1): (12, 11, 32, 31)}


def test_load_done_bbox_index_empty_for_older_sessions(tmp_path: Path) -> None:
    """Sessions written before the field existed yield an empty map --
    callers fall back to fire-time windows."""
    sess, idx, sub = _window_session(tmp_path, [[200, 100, 280, 140], [160, 100, 240, 140]])
    assert load_done_bbox_index(sess) == {}


def test_load_snap_times_prefers_fire_times_then_the_track_start(tmp_path: Path) -> None:
    sess = tmp_path / "session_t"
    sess.mkdir()
    records = [
        {"track_id": 1, "main_snaps": [1, 2], "main_snap_fire_unix": [100.5, 101.0]},
        # Recorded before the field existed: every snap gets the track's start.
        {"track_id": 2, "main_snaps": [3, 4], "time_start_unix": 200.0},
        # A list that doesn't line up with the snaps is not trusted.
        {"track_id": 3, "main_snaps": [1, 2], "main_snap_fire_unix": [1.0], "time_start_unix": 300},
        # One snap's time missing.
        {
            "track_id": 4,
            "main_snaps": [1, 2],
            "main_snap_fire_unix": [None, 401.0],
            "time_start_unix": 400.0,
        },
        {"track_id": 5, "main_snaps": [1]},  # no time at all: left out
        {"track_id": 6, "main_snaps": []},
    ]
    sess.joinpath("session_t_data.json").write_text(json.dumps(records))

    assert load_snap_times(sess) == {
        (1, 1): 100.5,
        (1, 2): 101.0,
        (2, 3): 200.0,
        (2, 4): 200.0,
        (3, 1): 300.0,
        (3, 2): 300.0,
        (4, 1): 400.0,
        (4, 2): 401.0,
    }


def test_load_snap_times_empty_without_a_readable_data_file(tmp_path: Path) -> None:
    sess = tmp_path / "session_t"
    sess.mkdir()
    assert load_snap_times(sess) == {}
    sess.joinpath("session_t_data.json").write_text("{not json")
    assert load_snap_times(sess) == {}


def test_window_scales_to_snap_pixels(tmp_path: Path) -> None:
    """Same independent x/y scaling as the single-bbox resolver."""
    sess = tmp_path / "session_s"
    sess.mkdir()
    Image.new("RGB", (400, 300), (10, 10, 10)).save(sess / "vehicle_1_main_1.jpg")
    sess.joinpath("session_s_data.json").write_text(
        json.dumps(
            [
                {
                    "track_id": 1,
                    "main_snaps": [1, 2],
                    "main_snap_bboxes": [[64, 36, 128, 108], [128, 36, 192, 108]],
                }
            ]
        )
    )
    sess.joinpath("session_s_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    idx, sub = load_bbox_index(sess)

    hint = resolve_bbox_hint_window(sess / "vehicle_1_main_1.jpg", 1, 1, idx, sub, lookahead=3)

    # Union in sub coords: (64,36,192,108); sx=0.625, sy=0.8333.
    assert hint == (40, 30, 120, 90)


# ----------------------------------------------------------------------
# Unreadable snaps (power-cut 0-byte files, 2026-10-23).


def test_image_size_reads_the_header(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    assert image_size(sess / "vehicle_1_main_1.jpg") == (400, 300)
    assert image_size(sess / "absent.jpg") is None


def test_empty_snap_gives_no_hint_instead_of_crashing(tmp_path: Path) -> None:
    """The file being written when the Orin lost power is 0 bytes; its hint
    is simply unavailable (alpr-run then records imread_failed)."""
    sess = _session(tmp_path)
    (sess / "vehicle_1_main_1.jpg").write_bytes(b"")
    idx, sub = load_bbox_index(sess)
    assert image_size(sess / "vehicle_1_main_1.jpg") is None
    assert resolve_bbox_hint(sess / "vehicle_1_main_1.jpg", 1, 1, idx, sub) is None
    assert resolve_bbox_hint_window(sess / "vehicle_1_main_1.jpg", 1, 1, idx, sub) is None


def test_image_size_survives_ultralytics_patched_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ultralytics replaces PIL.Image.open with a wrapper that, on failure,
    imports pi_heif -- so the error is ModuleNotFoundError, not OSError.
    That escaped the old (OSError, ValueError) catch and killed alpr-run."""

    def _patched_open(*args: object, **kwargs: object) -> None:
        raise ModuleNotFoundError("No module named 'pi_heif'")

    monkeypatch.setattr(Image, "open", _patched_open)
    sess = _session(tmp_path)
    idx, sub = load_bbox_index(sess)
    assert image_size(sess / "vehicle_1_main_1.jpg") is None
    assert resolve_bbox_hint(sess / "vehicle_1_main_1.jpg", 1, 1, idx, sub) is None


def _noise(path: Path, seed: int) -> np.ndarray:
    """A small JPEG unlike any other seed's. Returns its pixels, BGR."""
    import cv2

    pixels = np.random.default_rng(seed).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, quality=95)
    picture = cv2.imread(str(path))
    assert picture is not None
    return picture


def test_read_image_gives_the_pixels_cv2_imread_gives(tmp_path: Path) -> None:
    expected = _noise(tmp_path / "a.jpg", 1)
    for path in (tmp_path / "a.jpg", str(tmp_path / "a.jpg")):
        picture = read_image(path)
        assert picture is not None
        assert np.array_equal(picture, expected)
        picture[:] = 0  # callers blank parts of it in place


def test_read_image_returns_none_for_every_unreadable_file(tmp_path: Path) -> None:
    whole = tmp_path / "whole.jpg"
    _noise(whole, 1)
    data = whole.read_bytes()
    for name, damaged in {
        "empty": b"",  # the device lost power while writing it
        "zeros": bytes(len(data)),  # an interrupted pull
        "junk": bytes(range(256)) * 8,
        "cut short": data[: len(data) // 2],
        # An interrupted pull, too. The vehicles found in a snap are saved under
        # its name, so those of a half picture would outlive the next pull.
        "half zeros": data[: len(data) // 2] + bytes(len(data) - len(data) // 2),
        "without its end": data[:-2],
    }.items():
        path = tmp_path / "damaged.jpg"
        path.write_bytes(damaged)
        assert read_image(path) is None, name
    assert read_image(tmp_path / "missing.jpg") is None


# ----------------------------------------------------------------------
# read_ahead.


def test_read_ahead_gives_the_pictures_in_order(tmp_path: Path) -> None:
    paths: list[Path | None] = []
    expected: list[np.ndarray | None] = []
    for i in range(20):
        path = tmp_path / f"{i}.jpg"
        expected.append(_noise(path, i))
        paths.append(path)
    paths[7], expected[7] = None, None  # not needed
    (tmp_path / "12.jpg").write_bytes(b"")  # can't be read
    expected[12] = None

    got = list(read_ahead(paths))
    assert len(got) == 20
    for i, (picture, want) in enumerate(zip(got, expected, strict=True)):
        if want is None:
            assert picture is None, i
        else:
            assert picture is not None and np.array_equal(picture, want), i


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5])
def test_read_ahead_works_for_any_number_of_pictures(tmp_path: Path, n: int) -> None:
    path = tmp_path / "a.jpg"
    _noise(path, 1)
    got = list(read_ahead([path] * n, threads=2))  # at most four held
    assert [picture is not None for picture in got] == [True] * n


def test_read_ahead_opens_on_other_threads_and_only_what_is_needed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[tuple[str, str]] = []

    def record(path: str) -> None:
        opened.append((path, threading.current_thread().name))

    monkeypatch.setattr(snap_assets, "read_image", record)
    assert list(read_ahead(["a", None, "b", None])) == [None] * 4
    assert sorted(path for path, _thread in opened) == ["a", "b"]
    assert all(thread.startswith("read-ahead") for _path, thread in opened)


def test_read_ahead_never_holds_more_than_twice_the_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(snap_assets, "read_image", lambda path: path)
    taken: list[int] = []

    def paths() -> Iterator[str]:
        for i in range(100):
            taken.append(i)
            yield str(i)

    pictures = read_ahead(paths(), threads=3)
    assert taken == []  # nothing until the first picture is asked for
    assert next(pictures) == "0"
    assert len(taken) == 6
    assert [next(pictures) for _ in range(10)] == [str(i) for i in range(1, 11)]
    assert len(taken) == 16
    pictures.close()  # type: ignore[attr-defined]


def test_read_ahead_opens_no_more_once_its_caller_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    stopped = threading.Event()

    def slow_after_the_first(path: str) -> str:
        opened.append(path)
        if path != "0":
            stopped.wait(10)
        return path

    monkeypatch.setattr(snap_assets, "read_image", slow_after_the_first)
    pictures = read_ahead([str(i) for i in range(8)], threads=2)
    assert next(pictures) == "0"
    # Two threads are busy with "1" and "2"; "3" waits for one of them.
    threading.Timer(0.3, stopped.set).start()
    pictures.close()  # type: ignore[attr-defined]
    assert "3" not in opened and len(opened) <= 3


def test_read_ahead_passes_on_an_error_in_its_paths() -> None:
    def paths() -> Iterator[None]:
        yield None
        raise RuntimeError("lost the session")

    with pytest.raises(RuntimeError, match="lost the session"):
        list(read_ahead(paths()))


def test_snap_rate_reads_as_a_sentence() -> None:
    assert snap_rate(9347, 411.6) == "9347 snaps in 412 s (22.7 a second)"
    assert snap_rate(3, 0.0).startswith("3 snaps in 0 s (")  # too quick to time
