"""The inference command shared by ``makemodel``, ``bodytype`` and ``colour``.

``session_infer`` holds what the three commands have in common; these tests
run each command end to end on a small synthetic session with a tiny
random-init checkpoint (no training, no hub download), and pin what the
commands print and write, since the control panel and ``/stats`` read it. The
last part runs all three in one pass (``classify``) and holds it to the same
files.

torch isn't in CI's main job, so the module is skipped there and runs in the
``test-torch`` job.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from streettracker.analysis import snap_assets, stationary, vehicle_locator  # noqa: E402
from streettracker.analysis.makemodel import (  # noqa: E402
    bodytype_infer,
    classify,
    colour_infer,
    infer,
    session_infer,
)
from streettracker.analysis.makemodel.bodytype_infer import BodyTypeClassifier  # noqa: E402
from streettracker.analysis.makemodel.colour_infer import ColourClassifier  # noqa: E402
from streettracker.analysis.makemodel.model import MakeModelNet, save_checkpoint  # noqa: E402
from streettracker.analysis.makemodel.session_infer import (  # noqa: E402
    SnapClassifier,
    TopOneClassifier,
    aggregate_top_one,
)
from streettracker.cli.commands import find_command  # noqa: E402
from streettracker.common.schema import TrackRecord  # noqa: E402
from streettracker.control.local_sessions import session_info  # noqa: E402
from streettracker.control.playbooks import (  # noqa: E402
    PlaybookContext,
    Step,
    enrich_steps,
    platecheck_steps,
    reinfer_steps,
    relabel_steps,
)
from streettracker.control.progress import make_parser  # noqa: E402

from ...record_shapes import assert_files_fit  # noqa: E402

_BODY_TYPES = ("hatchback", "suv", "van")
_COLOURS = ("white", "black", "red", "blue")
_MAKES = ("AUDI", "BMW", "FORD")

Main = Callable[[list[str]], int]


def _checkpoint(tmp_path: Path, head: str, names: tuple[str, ...], **extra: object) -> Path:
    torch.manual_seed(0)
    net = MakeModelNet({head: len(names)}, pretrained=False)
    path = tmp_path / f"{head}.pt"
    meta = {f"{head}_names": list(names), "input_size": 224, **extra}
    save_checkpoint(net, path, metadata=meta)
    return path


def _body_checkpoint(tmp_path: Path, **extra: object) -> Path:
    return _checkpoint(tmp_path, "body_type", _BODY_TYPES, **extra)


def _colour_checkpoint(tmp_path: Path, **extra: object) -> Path:
    return _checkpoint(tmp_path, "colour", _COLOURS, **extra)


def _make_checkpoint(tmp_path: Path) -> Path:
    return _checkpoint(tmp_path, "make", _MAKES, kind="uk_make")


def _session(tmp_path: Path) -> Path:
    """Five vehicle snaps: track 1 twice, track 2 once, track 3 with no
    recorded box, and track 4 with an empty (unreadable) file."""
    sess = tmp_path / "session_x"
    sess.mkdir()
    for name in ("vehicle_1_main_1", "vehicle_1_main_2", "vehicle_2_main_1", "vehicle_3_main_1"):
        Image.new("RGB", (400, 300), (120, 60, 30)).save(sess / f"{name}.jpg")
    (sess / "vehicle_4_main_1.jpg").write_bytes(b"")
    box = [64, 36, 200, 180]
    records = [
        {"track_id": 1, "main_snaps": [1, 2], "main_snap_bboxes": [box, box]},
        {"track_id": 2, "main_snaps": [1], "main_snap_bboxes": [box]},
        {"track_id": 4, "main_snaps": [1], "main_snap_bboxes": [box]},
    ]
    (sess / "session_x_data.json").write_text(json.dumps(records))
    (sess / "session_x_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    return sess


def _load(sess: Path, suffix: str) -> list | dict:
    return json.loads((sess / f"session_x_{suffix}.json").read_text(encoding="utf-8"))


_IMAGE = np.zeros((300, 400, 3), dtype=np.uint8)
_BOX = (50, 40, 200, 180)


# ----------------------------------------------------------------------
# Classifiers.


def test_classifier_classes_share_one_base() -> None:
    assert issubclass(BodyTypeClassifier, TopOneClassifier)
    assert issubclass(ColourClassifier, TopOneClassifier)
    assert issubclass(infer.MakeModelClassifier, SnapClassifier)


def test_body_type_classifier_gives_the_top_class(tmp_path: Path) -> None:
    clf = BodyTypeClassifier(_body_checkpoint(tmp_path), device="cpu")
    assert clf.body_types == _BODY_TYPES
    pred = clf.classify(_IMAGE, _BOX)
    assert pred is not None
    name, conf = pred
    assert name in _BODY_TYPES
    assert 1 / len(_BODY_TYPES) <= conf <= 1.0  # the top of a softmax over three


def test_colour_classifier_gives_the_top_class(tmp_path: Path) -> None:
    clf = ColourClassifier(_colour_checkpoint(tmp_path), device="cpu")
    assert clf.colours == _COLOURS
    pred = clf.classify(_IMAGE, _BOX)
    assert pred is not None and pred[0] in _COLOURS


def test_top_one_classifier_needs_a_box(tmp_path: Path) -> None:
    clf = ColourClassifier(_colour_checkpoint(tmp_path), device="cpu")
    assert clf.classify(_IMAGE, None) is None
    assert clf.classify(_IMAGE, (10, 10, 10, 10)) is None  # no area


def test_classifying_is_repeatable(tmp_path: Path) -> None:
    clf = BodyTypeClassifier(_body_checkpoint(tmp_path), device="cpu")
    assert clf.classify(_IMAGE, _BOX) == clf.classify(_IMAGE, _BOX)


def test_a_checkpoint_for_another_head_is_refused(tmp_path: Path) -> None:
    colour = _colour_checkpoint(tmp_path)
    with pytest.raises(ValueError, match=r"is not a body-type model \(heads: \['colour'\]\)"):
        BodyTypeClassifier(colour, device="cpu")
    body = _body_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="is not a colour model"):
        ColourClassifier(body, device="cpu")


def test_a_checkpoint_without_class_names_is_refused(tmp_path: Path) -> None:
    net = MakeModelNet({"body_type": 3}, pretrained=False)
    path = tmp_path / "nameless.pt"
    save_checkpoint(net, path, metadata={"input_size": 224})
    with pytest.raises(ValueError, match="body-type checkpoint is missing 'body_type_names'"):
        BodyTypeClassifier(path, device="cpu")


@pytest.mark.parametrize(
    ("classifier", "head", "names"),
    [(BodyTypeClassifier, "body_type", _BODY_TYPES), (ColourClassifier, "colour", _COLOURS)],
)
def test_crop_settings_follow_the_checkpoint_or_the_arguments(
    tmp_path: Path, classifier: type[TopOneClassifier], head: str, names: tuple[str, ...]
) -> None:
    legacy = _checkpoint(tmp_path, head, names)
    clf = classifier(legacy, device="cpu")
    assert (clf.crop_mode, clf.pad_frac, clf.input_size) == ("hint", 0.1, 224)

    recorded = _checkpoint(
        tmp_path, head, names, crop_mode="plate", crop_pad_frac=0.2, input_size=384
    )
    clf = classifier(recorded, device="cpu")
    assert (clf.crop_mode, clf.pad_frac, clf.input_size) == ("fullframe", 0.2, 384)

    clf = classifier(recorded, device="cpu", crop_mode="hint", pad_frac=0.3, input_size=256)
    assert (clf.crop_mode, clf.pad_frac, clf.input_size) == ("hint", 0.3, 256)


# ----------------------------------------------------------------------
# The per-track vote.


def _row(track: int, value: str | None, conf: float | None) -> dict:
    return {"track_id": track, "kind": value, "conf": conf}


def test_vote_sums_confidence_and_reports_the_winners_best_read() -> None:
    rows = [_row(1, "suv", 0.6), _row(1, "van", 0.9), _row(1, "suv", 0.55)]
    (track,) = aggregate_top_one(rows, 0.5, field="kind")
    assert track == {
        "track_id": 1,
        "kind": "suv",  # 1.15 beats 0.9
        "conf": 0.6,
        "n_high_conf_reads": 3,
        "n_reads": 3,
    }


def test_vote_tie_goes_to_the_class_seen_first() -> None:
    rows = [_row(1, "van", 0.5), _row(1, "suv", 0.5)]
    assert aggregate_top_one(rows, 0.5, field="kind")[0]["kind"] == "van"


def test_vote_below_the_threshold_names_no_class_but_keeps_the_confidence() -> None:
    rows = [_row(7, "suv", 0.3), _row(7, "suv", 0.44444)]
    (track,) = aggregate_top_one(rows, 0.5, field="kind")
    assert track["kind"] is None
    assert track["conf"] == 0.4444
    assert track["n_high_conf_reads"] == 0


def test_vote_skips_snaps_with_no_prediction_and_sorts_by_track() -> None:
    rows = [_row(9, "suv", 0.8), _row(3, None, None), _row(2, "van", 0.7)]
    assert [t["track_id"] for t in aggregate_top_one(rows, 0.5, field="kind")] == [2, 9]


def test_vote_can_mark_its_value_as_a_prediction() -> None:
    (track,) = aggregate_top_one(
        [_row(1, "red", 0.9)], 0.5, field="kind", source_field="kind_source"
    )
    assert list(track) == [
        "track_id",
        "kind",
        "kind_source",
        "conf",
        "n_high_conf_reads",
        "n_reads",
    ]
    assert track["kind_source"] == "cnn"


def test_each_modules_vote_uses_its_own_field() -> None:
    body = bodytype_infer.aggregate_by_track(
        [{"track_id": 1, "body_type": "suv", "conf": 0.9}], 0.5
    )
    assert list(body[0]) == ["track_id", "body_type", "conf", "n_high_conf_reads", "n_reads"]
    colour = colour_infer.aggregate_by_track([{"track_id": 1, "colour": "red", "conf": 0.9}], 0.5)
    assert list(colour[0]) == [
        "track_id",
        "colour",
        "colour_source",
        "conf",
        "n_high_conf_reads",
        "n_reads",
    ]


# ----------------------------------------------------------------------
# The commands, end to end.


def test_bodytype_command_writes_both_files(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    rc = bodytype_infer.main(
        [str(sess), "--model", str(_body_checkpoint(tmp_path)), "--cpu", "--conf-threshold", "0"]
    )
    assert rc == 0

    per_image = _load(sess, "bodytype")
    assert [row["image"] for row in per_image] == [
        "vehicle_1_main_1.jpg",
        "vehicle_1_main_2.jpg",
        "vehicle_2_main_1.jpg",
        "vehicle_3_main_1.jpg",
        "vehicle_4_main_1.jpg",
    ]
    first = per_image[0]
    assert list(first) == [
        "track_id",
        "snap_index",
        "image",
        "has_bbox",
        "crop_source",
        "box",
        "body_type",
        "conf",
    ]
    assert (first["track_id"], first["snap_index"]) == (1, 1)
    assert first["has_bbox"] is True and first["crop_source"] == "hint"
    assert first["box"] == [40, 30, 125, 150]  # the sub-stream box, scaled to the snap
    assert first["body_type"] in _BODY_TYPES
    assert first["conf"] == round(first["conf"], 4)

    # No recorded box, and an unreadable file: a row each, with no prediction.
    for row in per_image[3:]:
        assert (row["body_type"], row["conf"]) == (None, None)
    assert per_image[3]["has_bbox"] is False and per_image[3]["box"] is None

    # The legacy hint crop has no stationary-vehicle guard, so no stamp.
    assert list(_load(sess, "bodytype_by_track")) == ["tracks"]
    tracks = _load(sess, "bodytype_by_track")["tracks"]
    assert [t["track_id"] for t in tracks] == [1, 2]
    assert list(tracks[0]) == ["track_id", "body_type", "conf", "n_high_conf_reads", "n_reads"]
    assert tracks[0]["n_reads"] == 2 and tracks[1]["n_reads"] == 1


def test_colour_command_marks_its_tracks_as_predictions(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    rc = colour_infer.main(
        [str(sess), "--model", str(_colour_checkpoint(tmp_path)), "--cpu", "--conf-threshold", "0"]
    )
    assert rc == 0
    assert list(_load(sess, "colour")[0])[-2:] == ["colour", "conf"]
    tracks = _load(sess, "colour_by_track")["tracks"]
    assert [t["track_id"] for t in tracks] == [1, 2]
    assert all(t["colour"] in _COLOURS and t["colour_source"] == "cnn" for t in tracks)


def test_make_command_writes_ranked_candidates(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    rc = infer.main(
        [str(sess), "--model", str(_make_checkpoint(tmp_path)), "--cpu", "--top-k", "2"]
    )
    assert rc == 0
    per_image = _load(sess, "makemodel")
    assert list(per_image[0]) == [
        "track_id",
        "snap_index",
        "image",
        "has_bbox",
        "crop_source",
        "box",
        "top_k",
    ]
    assert [len(row["top_k"]) for row in per_image] == [2, 2, 2, 0, 0]
    assert list(per_image[0]["top_k"][0]) == ["make", "model", "year", "conf"]
    assert [t["track_id"] for t in _load(sess, "makemodel_by_track")["tracks"]] == [1, 2]


def test_a_high_threshold_leaves_every_track_unnamed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sess = _session(tmp_path)
    args = [str(sess), "--model", str(_body_checkpoint(tmp_path)), "--cpu"]
    assert bodytype_infer.main([*args, "--conf-threshold", "1.5"]) == 0
    tracks = _load(sess, "bodytype_by_track")["tracks"]
    assert [t["body_type"] for t in tracks] == [None, None]
    assert all(t["conf"] > 0 and t["n_high_conf_reads"] == 0 for t in tracks)
    assert capsys.readouterr().out.splitlines()[-1] == "[bodytype] 2 tracks, 0 confident (>= 1.5); "


def test_limit_takes_the_first_snaps(tmp_path: Path) -> None:
    sess = _session(tmp_path)
    args = [str(sess), "--model", str(_colour_checkpoint(tmp_path)), "--cpu", "--limit", "2"]
    assert colour_infer.main(args) == 0
    assert [row["image"] for row in _load(sess, "colour")] == [
        "vehicle_1_main_1.jpg",
        "vehicle_1_main_2.jpg",
    ]


def test_model_defaults_to_the_modules_production_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Read when the command runs, so pointing DEFAULT_MODEL elsewhere works.
    monkeypatch.setattr(bodytype_infer, "DEFAULT_MODEL", _body_checkpoint(tmp_path))
    sess = _session(tmp_path)
    assert bodytype_infer.main([str(sess), "--cpu"]) == 0
    assert (sess / "session_x_bodytype.json").is_file()


# ----------------------------------------------------------------------
# What the commands print. The control panel reads these lines.


def test_bodytype_command_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sess = _session(tmp_path)
    args = [str(sess), "--model", str(_body_checkpoint(tmp_path)), "--cpu"]
    assert bodytype_infer.main([*args, "--conf-threshold", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == (
        "[bodytype] 5 snaps; 4 per-snap bboxes; device=cpu; 3 classes; input=224px; "
        "crop=hint pad=0.1"
    )
    assert lines[1] == "  5/5 classified"
    assert lines[2] == f"[bodytype] wrote {sess / 'session_x_bodytype.json'}"
    assert lines[3] == f"[bodytype] wrote {sess / 'session_x_bodytype_by_track.json'}"
    assert re.fullmatch(r"\[bodytype\] 5 snaps in \d+ s \([\d.]+ a second\)", lines[4])
    assert re.fullmatch(
        r"\[bodytype\] 2 tracks, 2 confident \(>= 0\.0\); (\w+=\d+)( \w+=\d+)?", lines[5]
    )
    assert len(lines) == 6


def test_make_command_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sess = _session(tmp_path)
    args = [str(sess), "--model", str(_make_checkpoint(tmp_path)), "--cpu"]
    assert infer.main([*args, "--conf-threshold", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert lines[0] == (
        "[makemodel] 5 snaps; 4 per-snap bboxes; device=cpu; 3 makes (make-only); "
        "input=224px; crop=hint pad=0.25"
    )
    assert lines[1] == "  5/5 classified"
    assert lines[2] == f"[makemodel] wrote {sess / 'session_x_makemodel.json'}"
    assert lines[3] == f"[makemodel] wrote {sess / 'session_x_makemodel_by_track.json'}"
    assert re.fullmatch(r"\[makemodel\] 5 snaps in \d+ s \([\d.]+ a second\)", lines[4])
    assert lines[5].startswith(
        "[makemodel] 2 tracks classified, 2 above conf 0.0 (2 snaps had no vehicle box; "
        "crop sources {"
    )


@pytest.mark.parametrize(
    ("kind", "main", "checkpoint"),
    [
        ("makemodel", infer.main, _make_checkpoint),
        ("bodytype", bodytype_infer.main, _body_checkpoint),
        ("colour", colour_infer.main, _colour_checkpoint),
    ],
    ids=["makemodel", "bodytype", "colour"],
)
def test_the_panel_reads_progress_from_each_commands_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
    main: Main,
    checkpoint: Callable[[Path], Path],
) -> None:
    """What the command prints, fed to the parser the control panel picks for
    it, must move the progress bar to the end. Until 2026-11 the panel matched
    none of these commands' progress lines, and no test joined the two."""
    command = {
        "makemodel": infer.MakeInference,
        "bodytype": bodytype_infer.BodyTypeInference,
        "colour": colour_infer.ColourInference,
    }[kind]
    monkeypatch.setattr(command, "progress_every", 2)  # several lines from five snaps
    sess = _session(tmp_path)
    assert main([str(sess), "--model", str(checkpoint(tmp_path)), "--cpu"]) == 0
    lines = capsys.readouterr().out.splitlines()

    parser = make_parser(kind)
    counts = []
    for line in lines:
        parser.feed(line)
        counts.append((parser.progress.current, parser.progress.total))
    assert (2, 5) in counts and (4, 5) in counts
    assert counts[-1] == (5, 5)
    assert parser.progress.frac == 1.0
    # The job's summary in the panel is the command's closing line.
    assert parser.progress.summary == lines[-1].strip()
    assert parser.progress.summary.startswith(f"[{kind}] 2 tracks")


@pytest.mark.parametrize(
    ("module", "private_class", "every"),
    [(infer, "MakeInference", 100), (bodytype_infer, "BodyTypeInference", 200)],
)
def test_progress_is_printed_at_a_fixed_interval_and_at_the_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    module: object,
    private_class: str,
    every: int,
) -> None:
    command = getattr(module, private_class)
    assert command.progress_every == every

    monkeypatch.setattr(command, "progress_every", 2)
    sess = _session(tmp_path)
    make = command is infer.MakeInference
    ckpt = _make_checkpoint(tmp_path) if make else _body_checkpoint(tmp_path)
    assert module.main([str(sess), "--model", str(ckpt), "--cpu"]) == 0  # type: ignore[attr-defined]
    progress = [line for line in capsys.readouterr().out.splitlines() if "classified" in line]
    assert progress[:3] == ["  2/5 classified", "  4/5 classified", "  5/5 classified"]


_COMMANDS: list[tuple[str, Main, str]] = [
    ("makemodel", infer.main, "streettracker makemodel-train-uk ..."),
    ("bodytype", bodytype_infer.main, "makemodel-train-uk ... --target body_type"),
    ("colour", colour_infer.main, "makemodel-train-uk ... --target colour"),
]


@pytest.mark.parametrize(("tag", "main", "train_command"), _COMMANDS, ids=[c[0] for c in _COMMANDS])
def test_refusals(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tag: str,
    main: Main,
    train_command: str,
) -> None:
    missing_dir = tmp_path / "missing"
    assert main([str(missing_dir)]) == 2
    assert capsys.readouterr().out == f"[{tag}] not a directory: {missing_dir}\n"

    sess = tmp_path / "session_empty"
    sess.mkdir()
    no_model = tmp_path / "nope.pt"
    assert main([str(sess), "--model", str(no_model)]) == 1
    # The second line is aligned under the first line's text.
    assert capsys.readouterr().out == (
        f"[{tag}] checkpoint not found: {no_model}\n"
        f"{' ' * (len(tag) + 3)}train one (`{train_command}`) and copy its best.pt here, "
        f"or pass --model <path>.\n"
    )


# ----------------------------------------------------------------------
# A vehicle stopped in the road. Five tracks pass a van, a minute apart, and
# in each snap the van is the only vehicle the detector finds on the road.

_VAN = (300.0, 60.0, 380.0, 130.0, 0.9)


def _street(tmp_path: Path) -> Path:
    sess = tmp_path / "session_x"
    sess.mkdir()
    records = []
    for track in range(1, 6):
        Image.new("RGB", (400, 300), (120, 60, 30)).save(sess / f"vehicle_{track}_main_1.jpg")
        records.append(
            {
                "track_id": track,
                "main_snaps": [1],
                "main_snap_bboxes": [[320, 60, 448, 156]],  # beside the van, not on it
                "main_snap_fire_unix": [1000.0 + 60.0 * track],
            }
        )
    (sess / "session_x_data.json").write_text(json.dumps(records))
    (sess / "session_x_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    return sess


def _stub_vehicle_detector(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Stand in for YOLO: every snap shows the van. Returns the call log."""
    calls: list[int] = []

    def factory(*_args: object, **_kwargs: object) -> Callable[[np.ndarray], list]:
        def detect(_image: np.ndarray) -> list:
            calls.append(1)
            return [_VAN]

        return detect

    monkeypatch.setattr(vehicle_locator, "yolo_vehicle_detector", factory)
    return calls


def _fullframe_args(tmp_path: Path, sess: Path, head: str = "colour") -> list[str]:
    """A checkpoint trained on plate-anchored crops, so it infers fullframe."""
    names = {"colour": _COLOURS, "body_type": _BODY_TYPES, "make": _MAKES}[head]
    extra = {"kind": "uk_make"} if head == "make" else {}
    ckpt = _checkpoint(tmp_path, head, names, crop_mode="plate", crop_pad_frac=0.1, **extra)
    no_polygon = str(tmp_path / "no_road_polygon.json")
    return [str(sess), "--model", str(ckpt), "--cpu", "--road-polygon", no_polygon]


def test_a_stationary_vehicle_is_not_classified_as_the_cars_passing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _stub_vehicle_detector(monkeypatch)
    sess = _street(tmp_path)
    assert colour_infer.main([*_fullframe_args(tmp_path, sess), "--conf-threshold", "0"]) == 0
    lines = capsys.readouterr().out.splitlines()

    # First and last tracks: nothing shows the van before the one or after
    # the other, so they keep it. The three between were only passing.
    rows = _load(sess, "colour")
    assert [(r["track_id"], r["has_bbox"], r["crop_source"]) for r in rows] == [
        (1, True, "trajectory"),
        (2, False, None),
        (3, False, None),
        (4, False, None),
        (5, True, "trajectory"),
    ]
    assert all(r["colour"] is None and r["conf"] is None for r in rows[1:4])
    assert [t["track_id"] for t in _load(sess, "colour_by_track")["tracks"]] == [1, 5]

    assert lines[1] == "  5/5 classified"
    assert lines[2] == "[colour] stationary vehicles: 3 crops refused (3 snaps left with no crop)"
    assert lines[3] == f"[colour] wrote {sess / 'session_x_colour.json'}"
    assert lines[-1].startswith("[colour] 2 tracks, 2 confident")
    assert len(calls) == 5  # the second look needs no detection

    vehicles = _load(sess, "stationary_vehicles")["vehicles"]
    assert [(v["box"], v["n_crops"], v["n_tracks"]) for v in vehicles] == [
        ([300, 60, 380, 130], 3, 3)
    ]

    # The panel still ends on the closing line as the job's summary.
    parser = make_parser("colour")
    for line in lines:
        parser.feed(line)
    assert (parser.progress.current, parser.progress.total) == (5, 5)
    assert parser.progress.summary == lines[-1].strip()


def test_a_later_command_knows_the_stationary_vehicles_from_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = _stub_vehicle_detector(monkeypatch)
    sess = _street(tmp_path)
    args = _fullframe_args(tmp_path, sess)
    assert colour_infer.main(args) == 0
    first = _load(sess, "colour")
    capsys.readouterr()

    # The boxes are cached now: the same rows, with no second look needed.
    assert colour_infer.main(args) == 0
    out = capsys.readouterr().out
    assert "[colour] stationary vehicles: 3 crops refused (3 snaps left with no crop)" in out
    assert _load(sess, "colour") == first
    assert len(calls) == 5


def test_the_track_file_is_stamped_with_the_guards_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_vehicle_detector(monkeypatch)
    sess = _street(tmp_path)
    assert colour_infer.main(_fullframe_args(tmp_path, sess)) == 0
    payload = _load(sess, "colour_by_track")
    assert list(payload) == ["stationary_guard", "tracks"]
    assert payload["stationary_guard"] == stationary.guard_rule()
    # Each row names its crop.
    assert [r["box"] for r in _load(sess, "colour")] == [
        [300, 60, 380, 130],
        None,
        None,
        None,
        [300, 60, 380, 130],
    ]


# ----------------------------------------------------------------------
# --only-changed: the guard applied to a session inferred before it.

_HEADS: list[tuple[str, str, Main]] = [
    ("makemodel", "make", infer.main),
    ("bodytype", "body_type", bodytype_infer.main),
    ("colour", "colour", colour_infer.main),
]


def _infer_before_the_guard(sess: Path, tag: str, main: Main, args: list[str]) -> None:
    """Leave the files a run from before 2026-11-14 left: no stationary
    vehicles found, rows that don't name their crop, and no stamp."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vehicle_locator, "find_stationary_vehicles", lambda _sightings: {})
        assert main(args) == 0
    rows = _load(sess, tag)
    assert isinstance(rows, list)
    for row in rows:
        del row["box"]
    (sess / f"session_x_{tag}.json").write_text(json.dumps(rows))
    tracks = _load(sess, f"{tag}_by_track")
    assert isinstance(tracks, dict)
    del tracks["stationary_guard"]
    (sess / f"session_x_{tag}_by_track.json").write_text(json.dumps(tracks))
    (sess / "session_x_stationary_vehicles.json").unlink()


@pytest.mark.parametrize(("tag", "head", "main"), _HEADS, ids=[h[0] for h in _HEADS])
def test_only_changed_classifies_just_the_crops_the_guard_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tag: str,
    head: str,
    main: Main,
) -> None:
    calls = _stub_vehicle_detector(monkeypatch)
    sess = _street(tmp_path)
    args = _fullframe_args(tmp_path, sess, head)
    _infer_before_the_guard(sess, tag, main, args)
    before = _load(sess, tag)
    # Before the guard, the van was every track's crop.
    assert [r["has_bbox"] for r in before] == [True] * 5
    capsys.readouterr()

    assert main([*args, "--only-changed"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == f"[{tag}] kept 2 saved rows whose crop is unchanged; 3 snaps to classify"
    assert lines[2] == "  3/3 classified"
    assert lines[3] == f"[{tag}] stationary vehicles: 3 crops refused (3 snaps left with no crop)"
    assert len(calls) == 5  # the boxes were cached: no detection

    patched = _load(sess, tag)
    patched_tracks = _load(sess, f"{tag}_by_track")
    assert [r["has_bbox"] for r in patched] == [True, False, False, False, True]
    # Tracks 1 and 5 keep their saved predictions, now naming their crop.
    for i in (0, 4):
        assert patched[i] == {**before[i], "box": [300, 60, 380, 130]}
    assert patched_tracks["stationary_guard"] == stationary.guard_rule()
    assert sorted(t["track_id"] for t in patched_tracks["tracks"]) == [1, 5]

    # Exactly what classifying every snap gives.
    assert main(args) == 0
    assert _load(sess, tag) == patched
    assert _load(sess, f"{tag}_by_track") == patched_tracks


def test_only_changed_keeps_every_row_when_no_crop_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_vehicle_detector(monkeypatch)
    sess = _street(tmp_path)
    args = _fullframe_args(tmp_path, sess)
    assert colour_infer.main(args) == 0
    first = _load(sess, "colour")
    capsys.readouterr()

    assert colour_infer.main([*args, "--only-changed"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "[colour] kept 5 saved rows whose crop is unchanged; 0 snaps to classify"
    assert lines[2] == "[colour] stationary vehicles: 3 crops refused (3 snaps left with no crop)"
    assert not any(" a second" in line for line in lines)  # nothing classified, no speed
    assert _load(sess, "colour") == first

    # No progress lines, and the panel still ends on the closing line.
    parser = make_parser("colour")
    for line in lines:
        parser.feed(line)
    assert parser.progress.summary == lines[-1].strip()
    assert lines[-1].startswith("[colour] 2 tracks, ")


def test_only_changed_classifies_every_snap_when_the_rows_came_from_another_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_vehicle_detector(monkeypatch)
    sess = _street(tmp_path)
    args = _fullframe_args(tmp_path, sess)
    assert colour_infer.main(args) == 0
    fresh = _load(sess, "colour")
    assert isinstance(fresh, list)
    # What another checkpoint might have said about the same crops.
    other = [{**r, "conf": 0.99} if r["colour"] else r for r in fresh]
    (sess / "session_x_colour.json").write_text(json.dumps(other))
    capsys.readouterr()

    assert colour_infer.main([*args, "--only-changed"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == (
        "[colour] 2 of 2 saved rows checked differ from this checkpoint's; classifying every snap"
    )
    assert lines[2] == "  5/5 classified"
    assert _load(sess, "colour") == fresh


def test_only_changed_with_no_saved_rows_classifies_every_snap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stub_vehicle_detector(monkeypatch)
    sess = _street(tmp_path)
    assert colour_infer.main([*_fullframe_args(tmp_path, sess), "--only-changed"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "[colour] no saved rows in session_x_colour.json; classifying every snap"
    assert lines[2] == "  5/5 classified"
    assert len(_load(sess, "colour")) == 5


@pytest.mark.parametrize(
    ("tag", "main", "checkpoint"),
    [
        ("makemodel", infer.main, _make_checkpoint),
        ("bodytype", bodytype_infer.main, _body_checkpoint),
        ("colour", colour_infer.main, _colour_checkpoint),
    ],
    ids=["makemodel", "bodytype", "colour"],
)
def test_a_session_with_no_vehicle_snaps_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tag: str,
    main: Main,
    checkpoint: Callable[[Path], Path],
) -> None:
    sess = tmp_path / "session_empty"
    sess.mkdir()
    Image.new("RGB", (40, 30)).save(sess / "person_1_main_1.jpg")
    assert main([str(sess), "--model", str(checkpoint(tmp_path)), "--cpu"]) == 1
    assert capsys.readouterr().out == f"[{tag}] no vehicle_*_main_*.jpg snaps in {sess}\n"
    assert not list(sess.glob("*.json"))


# ----------------------------------------------------------------------
# All three in one pass: ``classify``. Every snap here is different, so a crop
# or a row that ended up with the wrong snap would show.

_SCENE: dict[tuple[int, int], list[tuple[float, float, float, float, float]]] = {
    # The van stands there for tracks 1 to 5. Tracks 2 and 4 have a car of their
    # own, further from where they were expected than the van is.
    (1, 1): [_VAN],
    (2, 1): [_VAN, (20.0, 100.0, 130.0, 190.0, 0.8)],
    (3, 1): [_VAN],
    (4, 1): [_VAN, (40.0, 90.0, 140.0, 200.0, 0.8)],
    (5, 1): [_VAN],
    (6, 1): [],  # no vehicle in view
    (8, 1): [(120.0, 80.0, 230.0, 170.0, 0.9)],
    (8, 2): [(180.0, 80.0, 290.0, 175.0, 0.9)],
}
_UNREADABLE = "vehicle_7_main_1.jpg"


def _snap_name(track: int, index: int) -> str:
    return f"vehicle_{track}_main_{index}.jpg"


def _scene(folder: Path) -> Path:
    sess = folder / "session_x"
    sess.mkdir(parents=True)
    records: dict[int, dict] = {}
    for number, (track, index) in enumerate(_SCENE, 1):
        tiles = np.random.default_rng(number).integers(0, 256, (15, 20, 3), dtype=np.uint8)
        pixels = tiles.repeat(20, axis=0).repeat(20, axis=1)
        pixels[:16, :16] = number * 20  # which snap this is, for the stub detector
        Image.fromarray(pixels).save(sess / _snap_name(track, index), quality=95)
        record = records.setdefault(
            track,
            {
                "track_id": track,
                "main_snaps": [],
                "main_snap_bboxes": [],
                "main_snap_fire_unix": [],
            },
        )
        record["main_snaps"].append(index)
        record["main_snap_bboxes"].append([320, 60, 448, 156])  # beside the van, not on it
        record["main_snap_fire_unix"].append(1000.0 + 60.0 * track + index)
    (sess / _UNREADABLE).write_bytes(b"")
    (sess / "session_x_data.json").write_text(json.dumps(list(records.values())))
    (sess / "session_x_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    return sess


def _answer_from_the_pixels(net: MakeModelNet, crop: torch.Tensor) -> dict:
    """In place of the network's own answer, which is the same for every crop
    until it is trained: how bright each upright strip of the crop is."""
    return {
        head: torch.stack([part.mean(dim=(1, 2, 3)) for part in crop.tensor_split(n, dim=3)], 1)
        for head, n in net.head_sizes.items()
    }


@pytest.fixture
def heads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The three production checkpoints, small, with crops of their own size,
    and a detector that knows each snap's vehicles. Returns its call log."""
    monkeypatch.setattr(MakeModelNet, "forward", _answer_from_the_pixels)
    calls: list[int] = []

    def factory(*_args: object, **_kwargs: object) -> Callable[[np.ndarray], list]:
        def detect(image: np.ndarray) -> list:
            number = round(float(image[4:12, 4:12].mean()) / 20)
            calls.append(number)
            return list(_SCENE.values())[number - 1]

        return detect

    monkeypatch.setattr(vehicle_locator, "yolo_vehicle_detector", factory)
    clean = {"crop_mode": "plate", "crop_pad_frac": 0.1}
    make = _checkpoint(tmp_path, "make", _MAKES, kind="uk_make", **{**clean, "input_size": 256})
    monkeypatch.setattr(infer, "DEFAULT_MODEL", make)
    monkeypatch.setattr(bodytype_infer, "DEFAULT_MODEL", _body_checkpoint(tmp_path, **clean))
    colour = _colour_checkpoint(tmp_path, **{**clean, "crop_pad_frac": 0.2})
    monkeypatch.setattr(colour_infer, "DEFAULT_MODEL", colour)
    return calls


def _args(sess: Path) -> list[str]:
    return [str(sess), "--cpu", "--road-polygon", str(sess / "no_road_polygon.txt")]


def _files(sess: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(sess.glob("*.json"))}


def _record_opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    opened: list[str] = []
    read_image = snap_assets.read_image

    def record(path: Path) -> np.ndarray | None:
        opened.append(Path(path).name)
        return read_image(path)

    monkeypatch.setattr(snap_assets, "read_image", record)
    return opened


def test_one_pass_writes_what_the_three_commands_write(tmp_path: Path, heads: list[int]) -> None:
    apart, together = _scene(tmp_path / "apart"), _scene(tmp_path / "together")
    for _tag, _head, main in _HEADS:
        assert main(_args(apart)) == 0
    assert classify.main(_args(together)) == 0
    assert _files(together) == _files(apart)
    assert len(_files(apart)) == 2 + 6 + 2  # the session's own, the results, and the boxes
    for tag, _head, _main in _HEADS:
        assert_files_fit(together, tag, f"{tag}_by_track")

    # The scene tests something: each crop gives its own answer, and the van
    # is the crop of nobody who was only passing it.
    rows = _load(together, "colour")
    assert [r["has_bbox"] for r in rows] == [
        True,
        True,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
    ]
    assert len({r["conf"] for r in rows if r["conf"] is not None}) == 6
    assert rows[1]["box"] == [20, 100, 130, 190] and rows[3]["box"] == [40, 90, 140, 200]
    assert heads == [1, 2, 3, 4, 5, 6, 7, 8] * 2  # one search a snap, for all three commands


def test_one_pass_opens_a_snap_once(
    tmp_path: Path, heads: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    sess = _scene(tmp_path)
    opened = _record_opened(monkeypatch)
    assert classify.main(_args(sess)) == 0
    every_snap = sorted([*(_snap_name(*key) for key in _SCENE), _UNREADABLE])
    # The second look opens again only the snaps that have another crop now.
    assert sorted(opened) == sorted([*every_snap, _snap_name(2, 1), _snap_name(4, 1)])

    # With the boxes cached, no command opens a snap that has nothing to crop.
    before = _files(sess)
    with_a_crop = [name for name in every_snap if name not in (_snap_name(3, 1), _snap_name(6, 1))]
    for main in (classify.main, infer.main, bodytype_infer.main, colour_infer.main):
        opened.clear()
        assert main(_args(sess)) == 0
        assert sorted(opened) == with_a_crop
    assert _files(sess) == before
    assert len(heads) == 8


def test_one_pass_output(
    tmp_path: Path,
    heads: list[int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(infer.MakeInference, "progress_every", 4)
    sess = _scene(tmp_path)
    assert classify.main(_args(sess)) == 0
    lines = capsys.readouterr().out.splitlines()

    header = "9 snaps; 8 per-snap bboxes; device=cpu"
    assert lines[:3] == [
        f"[makemodel] {header}; 3 makes (make-only); input=256px; crop=fullframe pad=0.1",
        f"[bodytype] {header}; 3 classes; input=224px; crop=fullframe pad=0.1",
        f"[colour] {header}; 4 classes; input=224px; crop=fullframe pad=0.2",
    ]
    assert lines[3:6] == ["  4/9 classified", "  8/9 classified", "  9/9 classified"]
    assert lines[6] == "[classify] stationary vehicles: 3 crops refused (1 snaps left with no crop)"
    assert lines[7:13] == [
        f"[{tag}] wrote {sess / f'session_x_{tag}{suffix}.json'}"
        for tag in ("makemodel", "bodytype", "colour")
        for suffix in ("", "_by_track")
    ]
    assert lines[13].startswith("[makemodel] 5 tracks classified, ")
    assert lines[14].startswith("[bodytype] 5 tracks, ")
    assert lines[15].startswith("[colour] 5 tracks, ")
    assert re.fullmatch(r"\[classify\] 9 snaps in \d+ s \([\d.]+ a second\)", lines[16])
    assert len(lines) == 17

    # The panel follows the count and keeps the line about the whole pass.
    parser = make_parser("classify")
    counts = []
    for line in lines:
        parser.feed(line)
        counts.append((parser.progress.current, parser.progress.total))
    assert (4, 9) in counts and counts[-1] == (9, 9)
    assert parser.progress.summary == lines[-1]


def test_one_pass_applies_the_guard_to_an_older_session(
    tmp_path: Path,
    heads: list[int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sess = _scene(tmp_path)
    for tag, _head, main in _HEADS:
        _infer_before_the_guard(sess, tag, main, _args(sess))
    # Colour was never done, and body type's saved answers can be told apart
    # from fresh ones (no spot check, which would replace them all here).
    (sess / "session_x_colour.json").unlink()
    rows = _load(sess, "bodytype")
    (sess / "session_x_bodytype.json").write_text(
        json.dumps([{**r, "conf": 0.1234} if r["conf"] else r for r in rows])
    )
    monkeypatch.setattr(session_infer, "SPOT_CHECKS", 0)
    capsys.readouterr()

    assert classify.main([*_args(sess), "--only-changed"]) == 0
    out = capsys.readouterr().out
    # Tracks 2 and 4 have another crop now, track 3 none, and track 7 can't be read.
    for tag in ("makemodel", "bodytype"):
        assert f"[{tag}] kept 5 saved rows whose crop is unchanged; 4 snaps to classify" in out
    assert "[colour] no saved rows in session_x_colour.json; classifying every snap" in out
    assert "  9/9 classified" in out
    kept = [r["conf"] == 0.1234 for r in _load(sess, "bodytype")]
    assert kept == [True, False, False, False, True, False, False, True, True]

    # The rest is what a full pass gives.
    patched = _files(sess)
    assert classify.main(_args(sess)) == 0
    full = _files(sess)
    assert {name for name in full if full[name] != patched[name]} == {
        "session_x_bodytype.json",
        "session_x_bodytype_by_track.json",
    }


def test_one_pass_refusals(
    tmp_path: Path,
    heads: list[int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "missing"
    assert classify.main([str(missing)]) == 2
    assert capsys.readouterr().out == f"[classify] not a directory: {missing}\n"

    empty = tmp_path / "session_empty"
    empty.mkdir()
    assert classify.main(_args(empty)) == 1
    assert capsys.readouterr().out == f"[classify] no vehicle_*_main_*.jpg snaps in {empty}\n"

    # One command's own settings belong to that command.
    sess = _scene(tmp_path)
    for option in ("--model", "--conf-threshold", "--pad-frac", "--crop-mode", "--top-k"):
        with pytest.raises(SystemExit):
            classify.main([*_args(sess), option, "1"])
    assert "unrecognized arguments" in capsys.readouterr().err

    # A checkpoint trained on other crops can't share the pass.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    monkeypatch.setattr(colour_infer, "DEFAULT_MODEL", _colour_checkpoint(legacy))
    assert classify.main(_args(sess)) == 1
    assert capsys.readouterr().out == (
        "[classify] the checkpoints need different crops (makemodel fullframe, "
        "bodytype fullframe, colour hint): run them one by one\n"
    )

    monkeypatch.setattr(bodytype_infer, "DEFAULT_MODEL", tmp_path / "nope.pt")
    assert classify.main(_args(sess)) == 1
    assert capsys.readouterr().out == (
        f"[bodytype] checkpoint not found: {tmp_path / 'nope.pt'}\n"
        f"           train one (`makemodel-train-uk ... --target body_type`) and copy its "
        f"best.pt here.\n"
    )
    assert not list(sess.glob("*_by_track.json"))


# ----------------------------------------------------------------------
# No snap of a vehicle. Two restarts in a row leave a session of a minute, in
# which no car may have passed (2026-12-27). That is a result like any other,
# but pictures that are gone are not.

_FOUR_COMMANDS: list[tuple[str, Main]] = [
    *((tag, main) for tag, _head, main in _HEADS),
    ("classify", classify.main),
]


def _record(track: int, class_id: int, class_name: str, main_snaps: list[int]) -> dict:
    return TrackRecord(
        track_id=track,
        class_id=class_id,
        class_name=class_name,
        time_start="2026-12-27T13:34:20+00:00",
        time_end="2026-12-27T13:34:34+00:00",
        time_start_unix=1798378460.0,
        time_end_unix=1798378474.0,
        time_start_s=10.0,
        time_end_s=24.0,
        duration_visible=14.0,
        direction="right to left",
        speed_px_s=60.0,
        color="unknown",
        lane="top",
        avg_confidence=0.8,
        displacement_px=800.0,
        net_displacement_px=780.0,
        num_detections=140,
        asset_prefix="person" if class_id == 0 else "vehicle",
        main_snaps=main_snaps,
    ).to_json_dict()


def _without_vehicles(folder: Path, records: list[dict]) -> Path:
    sess = folder / "session_x"
    sess.mkdir(parents=True)
    for record in records:
        for n in record["main_snaps"]:
            name = f"{record['asset_prefix']}_{record['track_id']}_main_{n}.jpg"
            Image.new("RGB", (40, 30)).save(sess / name)
    (sess / "session_x_data.json").write_text(json.dumps(records))
    (sess / "session_x_events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (sess / "session_x_meta.json").write_text(json.dumps({"frame_size": [640, 360]}))
    return sess


@pytest.mark.parametrize(("tag", "main"), _FOUR_COMMANDS, ids=[c[0] for c in _FOUR_COMMANDS])
def test_a_session_that_photographed_no_vehicle_gets_empty_results(
    tmp_path: Path, heads: list[int], tag: str, main: Main
) -> None:
    sess = _without_vehicles(tmp_path, [_record(2, 0, "person", [1])])
    assert main(_args(sess)) == 0
    for done in ("makemodel", "bodytype", "colour") if tag == "classify" else (tag,):
        assert _load(sess, done) == []
        # The guard's stamp, or the panel would offer to patch the session.
        assert _load(sess, f"{done}_by_track") == {
            "stationary_guard": stationary.guard_rule(),
            "tracks": [],
        }
    assert heads == []  # no snap was searched

    before = _files(sess)
    assert main([*_args(sess), "--only-changed"]) == 0
    assert _files(sess) == before


@pytest.mark.parametrize(("tag", "main"), _FOUR_COMMANDS, ids=[c[0] for c in _FOUR_COMMANDS])
def test_results_stay_when_the_vehicle_snaps_are_gone(
    tmp_path: Path, heads: list[int], capsys: pytest.CaptureFixture[str], tag: str, main: Main
) -> None:
    sess = _scene(tmp_path)
    assert main(_args(sess)) == 0
    before = _files(sess)
    for snap in sess.glob("vehicle_*_main_*.jpg"):
        snap.unlink()
    capsys.readouterr()
    assert main(_args(sess)) == 1
    assert capsys.readouterr().out == f"[{tag}] no vehicle_*_main_*.jpg snaps in {sess}\n"
    assert _files(sess) == before


@pytest.mark.parametrize(
    "records",
    [
        [],
        [_record(2, 0, "person", [1]), _record(7, 16, "dog", []), _record(9, 2, "car", [])],
    ],
    ids=["nothing-passed", "a-walk"],
)
def test_every_playbook_gets_past_a_session_without_vehicles(
    tmp_path: Path, heads: list[int], monkeypatch: pytest.MonkeyPatch, records: list[dict]
) -> None:
    """A failed step ends its playbook. Enrich then never came to the people
    step, and reinfer, newest session first, not to the sessions before it."""
    monkeypatch.chdir(tmp_path)  # away from this machine's own configs/
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    oauth = dict.fromkeys(("client_id", "client_secret", "token_url", "scope"), "none")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "dvsa.json").write_text(json.dumps({"x_api_key": "", "oauth": oauth}))
    output = tmp_path / "output"
    sess = _without_vehicles(output, records)

    def run(steps: list[Step]) -> None:
        for job in (step.job for step in steps if step.job is not None):
            command = find_command(job.kind)
            assert command is not None
            assert command.load()(job.args) == 0, job.kind

    run(enrich_steps(str(sess)))
    info = session_info(sess)
    assert (info.alpr_crop_mode, info.alpr_ocr_conf) == ("fullframe", "min_char")
    assert info.alpr_plate_colour is not None
    assert info.has_vehicles and info.has_makemodel and info.has_colour and info.has_people

    ctx = PlaybookContext(output_root=output, runs_dir=tmp_path, model_path=tmp_path / "make.pt")
    for of_every_session in (reinfer_steps, platecheck_steps, relabel_steps):
        run(of_every_session(ctx))
