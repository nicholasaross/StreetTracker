"""Tests for the shared plate gate (conf vs combined) and plate support."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from streettracker.analysis.alpr import base
from streettracker.analysis.alpr.gate import (
    PlateGate,
    load_plate_support,
    plates_with_support,
    read_passes,
    resolve_plate_gate,
    support_needed,
)


def _write(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg))


def test_conf_gate_is_a_plain_threshold() -> None:
    g = PlateGate()
    assert g.mode == "conf" and g.min_conf == 0.9 and not g.needs_support
    assert g.passes(0.95)
    assert not g.passes(0.85, n_agree=3, support=10)  # corroboration doesn't matter
    assert not g.passes(None)


def test_combined_gate_needs_confidence_and_corroboration() -> None:
    g = PlateGate(mode="combined", supported_conf=0.8, min_support=2)
    assert g.min_conf == 0.8 and g.needs_support
    assert g.passes(0.85, n_agree=1)  # another snap agrees
    assert g.passes(0.85, support=2)  # another track read it
    assert not g.passes(0.99, support=1)  # a lone confident read is not enough
    assert not g.passes(0.75, n_agree=4, support=9)  # below the confidence floor


def test_resolve_default_and_override(_isolated_plate_conf_config: Path) -> None:
    assert resolve_plate_gate() == (PlateGate(), "default")
    _write(_isolated_plate_conf_config, {"plate_gate": "combined"})
    gate, source = resolve_plate_gate(0.7)
    assert gate == PlateGate(conf_threshold=0.7) and source == "command line"


def test_resolve_combined_from_config(_isolated_plate_conf_config: Path) -> None:
    _write(
        _isolated_plate_conf_config,
        {
            "plate_gate": "combined",
            "supported_conf_threshold": 0.82,
            "min_support": 3,
            "plate_conf_threshold": 0.9,
            "_why": "comment keys are ignored",
        },
    )
    gate, source = resolve_plate_gate()
    assert gate == PlateGate("combined", 0.9, 0.82, 3)
    assert source == str(_isolated_plate_conf_config)
    # The plain threshold resolver still reads its own key from the same file.
    assert base.resolve_plate_conf_threshold() == (0.9, str(_isolated_plate_conf_config))


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({"plate_gate": "magic"}, "plate_gate must be one of"),
        ({"plate_gate": "combined", "min_support": 0}, "min_support"),
        ({"plate_gate": "combined", "min_support": True}, "min_support"),
        ({"supported_conf_threshold": 1.5}, r"\(0, 1\]"),
        ({"plate_gat": "combined"}, "unknown key"),
    ],
)
def test_resolve_rejects_bad_config(
    _isolated_plate_conf_config: Path, cfg: dict, match: str
) -> None:
    _write(_isolated_plate_conf_config, cfg)
    with pytest.raises(ValueError, match=match):
        resolve_plate_gate()


def _rollup(root: Path, session: str, reads: list[tuple[int, str]]) -> Path:
    d = root / session
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{session}_alpr_by_track.json"
    p.write_text(
        json.dumps(
            {
                "tracks": [
                    {"track_id": t, "best_preferred": {"ocr_text": plate, "ocr_conf": 0.9}}
                    for t, plate in reads
                ]
            }
        )
    )
    return p


def test_load_plate_support_counts_uk_shaped_best_reads(tmp_path: Path) -> None:
    _rollup(tmp_path, "session_20260101_000000", [(1, "AB12CDE"), (2, "AB12CDE"), (3, "X9")])
    _rollup(tmp_path, "session_20260102_000000", [(1, "AB12CDE"), (2, "LA68EWY")])
    support = load_plate_support(tmp_path)
    assert support == {"AB12CDE": 3, "LA68EWY": 1}  # "X9" isn't UK-shaped


def test_load_plate_support_refreshes_when_a_rollup_changes(tmp_path: Path) -> None:
    p = _rollup(tmp_path, "session_20260101_000000", [(1, "AB12CDE")])
    assert load_plate_support(tmp_path)["AB12CDE"] == 1
    _rollup(tmp_path, "session_20260101_000000", [(1, "AB12CDE"), (2, "AB12CDE")])
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))  # make the change visible
    assert load_plate_support(tmp_path)["AB12CDE"] == 2


def test_read_passes_uses_the_reads_own_agreement() -> None:
    g = PlateGate(mode="combined")
    read = {"ocr_text": "AB12 CDE", "ocr_conf": 0.85, "n_agree": 1}
    assert read_passes(g, read, {})
    assert not read_passes(g, {**read, "n_agree": 0}, {})
    assert read_passes(g, {**read, "n_agree": 0}, {"AB12CDE": 2})
    assert not read_passes(g, read, {}, n_agree=0)  # explicit override wins


def test_support_needed_says_what_a_read_waits_for() -> None:
    g = PlateGate(mode="combined", supported_conf=0.8, min_support=2)
    read = {"ocr_text": "ab12 cde", "ocr_conf": 0.85}
    assert support_needed(g, read) == ("AB12CDE",)
    assert support_needed(g, {**read, "n_agree": 1}) == ()  # another snap agrees
    assert support_needed(g, {**read, "ocr_conf": 0.75}) is None  # too unsure for any support
    assert plates_with_support(g, {"AB12CDE": 2, "CD34EFG": 1}) == {"AB12CDE"}


@pytest.mark.parametrize(
    "gate",
    [
        PlateGate(),
        PlateGate(conf_threshold=0.6),
        PlateGate("combined"),
        PlateGate("combined", min_support=1),
        PlateGate("combined", supported_conf=0.6, min_support=3),
    ],
)
def test_asking_in_two_steps_gives_the_answer_of_read_passes(gate: PlateGate) -> None:
    counts = [None, {}, *({"AB12CDE": n, "CD34EFG": 9} for n in range(5))]
    for conf in (None, 0.5, 0.7, 0.8, 0.85, 0.9, 1.0):
        for n_agree in (None, 0, 1, 2):
            read = {"ocr_text": "AB12 cde", "ocr_conf": conf, "n_agree": n_agree}
            needs = support_needed(gate, read)
            for support in counts:
                passes = needs is not None and plates_with_support(gate, support).issuperset(needs)
                assert passes == read_passes(gate, read, support), (read, support)


def test_load_plate_support_rereads_only_the_rollup_that_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streettracker.analysis.alpr import gate as gate_mod

    read: list[str] = []
    real = gate_mod._file_support

    def counting(path: Path):  # type: ignore[no-untyped-def]
        read.append(path.parent.name)
        return real(path)

    monkeypatch.setattr(gate_mod, "_file_support", counting)
    _rollup(tmp_path, "session_20260101_000000", [(1, "AB12CDE")])
    p = _rollup(tmp_path, "session_20260102_000000", [(1, "AB12CDE"), (2, "LA68EWY")])
    assert load_plate_support(tmp_path) == {"AB12CDE": 2, "LA68EWY": 1}
    assert read == ["session_20260101_000000", "session_20260102_000000"]

    assert load_plate_support(tmp_path) == {"AB12CDE": 2, "LA68EWY": 1}
    assert len(read) == 2  # nothing changed, nothing read

    _rollup(tmp_path, "session_20260102_000000", [(1, "LA68EWY")])
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert load_plate_support(tmp_path) == {"AB12CDE": 1, "LA68EWY": 1}
    assert read[2:] == ["session_20260102_000000"]


def test_load_plate_support_follows_sessions_coming_and_going(tmp_path: Path) -> None:
    import shutil

    _rollup(tmp_path, "session_20260101_000000", [(1, "AB12CDE")])
    assert load_plate_support(tmp_path) == {"AB12CDE": 1}
    _rollup(tmp_path, "session_20260102_000000", [(1, "AB12CDE")])
    assert load_plate_support(tmp_path) == {"AB12CDE": 2}
    shutil.rmtree(tmp_path / "session_20260101_000000")
    assert load_plate_support(tmp_path) == {"AB12CDE": 1}


def test_load_plate_support_reads_each_sessions_own_rollup(tmp_path: Path) -> None:
    """The rollup is found by the session directory's name, without listing
    the directory. A session with none, and a directory that isn't a session,
    contribute nothing."""
    _rollup(tmp_path, "session_20260101_000000", [(1, "AB12CDE")])
    (tmp_path / "session_20260102_000000").mkdir()  # pulled, not yet enriched
    stray = _rollup(tmp_path, "notes", [(1, "AB12CDE")])
    assert stray.is_file()
    assert load_plate_support(tmp_path) == {"AB12CDE": 1}
    assert load_plate_support(tmp_path / "missing") == {}
