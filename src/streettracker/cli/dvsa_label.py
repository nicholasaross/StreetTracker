"""DVSA MOT label accumulator: per-session plate -> make/model lookups.

    streettracker dvsa-label <session_dir>
        [--config configs/dvsa.json]
        [--conf-threshold X]
        [--limit N]
        [--re-label]

Reads ``<session>_alpr_by_track.json`` (produced by ``streettracker
alpr-run``), picks the tracks whose best preferred-pipeline OCR read
clears the plate confidence gate, and calls the DVSA MOT history API
for each distinct plate. Writes the harvest to
``<session>_dvsa_labels.json``, recording the gate it used. The gate is
the shared plate gate (``configs/alpr.json``: conf >= 0.9 by default, or the
combined agreement/support gate; see :mod:`streettracker.analysis.alpr.gate`);
``--conf-threshold`` forces a plain confidence gate for one run. Re-running at a different
gate re-attributes tracks from the cached labels without new lookups.

Re-running is idempotent: by default, plates already present in the
output file are skipped. Pass ``--re-label`` to overwrite all entries
(useful if the DVSA register has changed since, e.g. a private plate
moved to another vehicle). Plates that returned 404 are remembered
under the ``"unknown"`` list and not retried unless ``--re-label`` is
set. A 404 is usually an OCR misread, not a vehicle too new for an
MOT (the API returns new vehicles too; see
:meth:`DvsaClient.lookup_plate`), and a misread stays a misread.

The accumulator is the ground-truth source for the in-house
make/model classifier's regression test (see the planning doc at
``docs/makemodel_design.md`` and the approved plan file).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from streettracker.analysis.alpr.gate import (
    PlateGate,
    load_plate_support,
    read_passes,
    resolve_plate_gate,
)
from streettracker.analysis.dvsa import (
    DvsaClient,
    DvsaConfig,
    MotLookupResult,
    is_canonical_uk_plate,
)
from streettracker.analysis.parked import (
    PARKED_MIN_READ_CONF,
    ParkedDetection,
    best_unsuppressed_read,
    detect_parked,
    load_alpr_entries,
)
from streettracker.common.fileio import atomic_write_json, read_json, require_json
from streettracker.common.records import DvsaLabels, DvsaRow, PlateRollup, TrackRow
from streettracker.common.session_files import SessionFiles

logger = logging.getLogger(__name__)

# Default path matches the camera.json convention.
_DEFAULT_CONFIG_PATH = Path("configs/dvsa.json")

# The lookup count is printed every this many lookups. A lookup takes a few
# tenths of a second, so the control panel's bar moves about every ten seconds
# and a harvest of thousands of plates still prints only a few hundred lines.
_PROGRESS_EVERY = 25


def _report_lookups(done: int, total: int) -> None:
    """Print how many of this run's DVSA lookups have been made: once before
    the first, every :data:`_PROGRESS_EVERY`, and after the last. A run with
    nothing to look up prints no count.

    Keep the ``N/total looked up`` wording: the control panel's progress bar
    and ETA for this command are read from it (``DvsaLabelParser`` in
    ``control/progress.py``).
    """
    if total and (done == 0 or done % _PROGRESS_EVERY == 0 or done == total):
        print(f"[dvsa-label] {done}/{total} looked up", flush=True)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="streettracker dvsa-label",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("session_dir", type=Path)
    ap.add_argument(
        "--config",
        type=Path,
        default=_DEFAULT_CONFIG_PATH,
        help=(
            "Path to the dvsa.json credential file (default: "
            f"{_DEFAULT_CONFIG_PATH}). See configs/dvsa.example.json."
        ),
    )
    ap.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help=(
            "Force a plain confidence gate at this value for one run "
            "(default: the plate gate in configs/alpr.json, else conf >= 0.9). "
            "Reads that fail the gate count as unread."
        ),
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N distinct plates (0 = all). Smoke tests.",
    )
    ap.add_argument(
        "--re-label",
        action="store_true",
        help=(
            "Overwrite all existing labels, including 'unknown' plates. "
            "Default is incremental: only newly-present plates are looked up."
        ),
    )
    ap.add_argument(
        "--include-non-canonical",
        action="store_true",
        help=(
            "Look up plates whose shape does not match any of the UK car-"
            "plate formats (current 'LL00 LLL', 1983-2001 prefix, "
            "1963-1983 suffix). Off by default because the 2026-05-29 "
            "smoke test found 57 percent of high-conf 'reads' were OCR "
            "misreads (e.g. '123889', '1157WHT') that just burn API budget. "
            "Skipped plates land in the output's 'skipped_non_canonical' "
            "list for inspection."
        ),
    )
    ap.add_argument(
        "--no-parked-suppression",
        action="store_true",
        help=(
            "Disable the stationary-beacon filter. By default, tracks "
            "whose best read came from a PARKED car's static plate "
            "(same plate at a fixed image position across >=4 distinct "
            "moving tracks) are re-anchored to their own next-best read "
            "before plates are grouped -- otherwise dozens of passing "
            "cars inherit the parked car's plate and the make/model "
            "training corpus is mislabelled accordingly."
        ),
    )
    return ap


@dataclasses.dataclass(frozen=True, slots=True)
class _PlateRequest:
    """One distinct plate to look up, together with the set of track
    IDs that resolved to it."""

    plate: str
    plate_conf: float
    track_ids: list[int]


def _collect_plate_requests(
    by_track: PlateRollup,
    gate: PlateGate | float | None = None,
    *,
    conf_threshold: float | None = None,
    support: dict[str, int] | None = None,
    canonical_only: bool = True,
    detection: ParkedDetection | None = None,
) -> tuple[list[_PlateRequest], list[str]]:
    """Walk ``alpr_by_track.json`` and group its tracks by best-read
    plate. Per-plate aggregation avoids billing 80 lookups for the same
    car that BotSORT split into 80 tracks (the FD61PVX failure mode).

    When ``canonical_only`` (the default), plates that fail
    :func:`is_canonical_uk_plate` are returned in the second tuple
    element instead of the request list; the caller surfaces them in
    the output JSON's ``skipped_non_canonical`` field rather than
    billing them to DVSA. Set ``False`` to recover the pre-2026-05-29
    behaviour.
    """
    if conf_threshold is not None:
        gate = PlateGate(conf_threshold=float(conf_threshold))
    elif not isinstance(gate, PlateGate):
        # A bare threshold is the plain confidence gate.
        gate = PlateGate(conf_threshold=float(gate) if gate is not None else 0.9)
    by_plate: dict[str, _PlateRequest] = {}
    skipped_non_canonical: set[str] = set()
    for track in by_track.get("tracks", []):
        best = track.get("best_preferred")
        if not best:
            continue
        if detection is not None:
            try:
                key = (int(track["track_id"]), int(best.get("snap_index")))
            except (KeyError, TypeError, ValueError):
                key = None
            if key is not None and key in detection.suppressed:
                # Beacon read: the plate belongs to a parked car, not
                # this passing track. Re-anchor to the track's own best
                # remaining read, or drop the track from attribution.
                best = best_unsuppressed_read(
                    detection.reads_by_track.get(key[0], []),
                    detection.suppressed,
                    conf_threshold=gate.min_conf,
                    canonical_only=canonical_only,
                )
                if best is None:
                    continue
        plate = (best.get("ocr_text") or "").strip().upper().replace(" ", "")
        conf = float(best.get("ocr_conf") or 0.0)
        if not plate or not read_passes(gate, best, support):
            continue
        if canonical_only and not is_canonical_uk_plate(plate):
            skipped_non_canonical.add(plate)
            continue
        tid = int(track["track_id"])
        existing = by_plate.get(plate)
        if existing is None:
            by_plate[plate] = _PlateRequest(
                plate=plate,
                plate_conf=conf,
                track_ids=[tid],
            )
        else:
            existing.track_ids.append(tid)
            # Take the highest plate_conf seen across the group; the
            # frozen dataclass means we rebuild rather than mutate.
            if conf > existing.plate_conf:
                by_plate[plate] = dataclasses.replace(existing, plate_conf=conf)
    # Sort for stable output ordering -- humans diff these files.
    return sorted(by_plate.values(), key=lambda r: r.plate), sorted(skipped_non_canonical)


def _result_to_json(res: MotLookupResult, plate_conf: float, track_ids: list[int]) -> DvsaRow:
    return {
        "plate": res.registration,
        "plate_conf": plate_conf,
        "track_ids": sorted(track_ids),
        "make": res.make,
        "model": res.model,
        "year": res.year,
        "primary_colour": res.primary_colour,
        "fuel_type": res.fuel_type,
        "engine_size_cc": res.engine_size_cc,
        "looked_up_at": res.looked_up_at,
    }


def _load_existing(path: Path) -> DvsaLabels:
    """Return the previous output if present, or an empty skeleton."""
    if not path.exists():
        return {"labels": {}, "unknown": [], "skipped_non_canonical": []}
    try:
        prev: DvsaLabels = require_json(path)
    except json.JSONDecodeError as exc:
        logger.warning("[dvsa-label] %s is corrupt (%s) -- starting fresh.", path, exc)
        return {"labels": {}, "unknown": [], "skipped_non_canonical": []}
    # Be tolerant of older variants that may have omitted these keys
    # (pre-canonical-filter outputs).
    prev.setdefault("labels", {})
    prev.setdefault("unknown", [])
    prev.setdefault("skipped_non_canonical", [])
    return prev


@dataclasses.dataclass(slots=True)
class _Harvest:
    """The labels file, and what this run adds to it."""

    path: Path
    session_label: str
    gate: PlateGate
    n_plates: int  # the distinct plates that pass the gate now
    labels: dict[str, DvsaRow]
    unknown: set[str]
    skipped_non_canonical: set[str]

    @classmethod
    def open(
        cls,
        files: SessionFiles,
        gate: PlateGate,
        *,
        n_plates: int,
        skipped_non_canonical: list[str],
        re_label: bool,
    ) -> _Harvest:
        """Go on from the file as it is, or start afresh when every plate is
        to be asked about again. The skipped plates add up over the runs: the
        list is there to see what the shape filter keeps out."""
        existing = _load_existing(files.dvsa_labels)
        harvest = cls(
            path=files.dvsa_labels,
            session_label=files.label,
            gate=gate,
            n_plates=n_plates,
            labels=dict(existing["labels"]),
            unknown=set(existing["unknown"]),
            skipped_non_canonical=set(existing["skipped_non_canonical"]),
        )
        if re_label:
            harvest.labels.clear()
            harvest.unknown.clear()
            harvest.skipped_non_canonical.clear()
        harvest.skipped_non_canonical.update(skipped_non_canonical)
        return harvest

    def knows(self, plate: str) -> bool:
        """DVSA has answered for this plate, if only to say it has no such car."""
        return plate in self.labels or plate in self.unknown

    def clear_orphans(self, plates: set[str]) -> int:
        """Take the tracks off every labelled plate that is not among
        ``plates``, those with a read in the current rollup; returns how many.

        The plate keeps its DVSA data. Without this, a parked-beacon plate
        whose every read was suppressed (no genuine sighting left) would
        retain its stale host tracks from an older harvest -- and keep feeding
        mislabelled crops to the training corpus."""
        orphans = [r for p, r in self.labels.items() if p not in plates and r.get("track_ids")]
        for row in orphans:
            row["track_ids"] = []
        return len(orphans)

    def save(self) -> None:
        payload: DvsaLabels = {
            "session": self.session_label,
            "labelled_at": datetime.datetime.now(datetime.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "n_high_conf_plates": self.n_plates,
            # The confidence gate this harvest's track attributions reflect.
            "conf_threshold": self.gate.min_conf,
            # The full plate gate (mode + settings) since 2026-10-04.
            "plate_gate": self.gate.to_json(),
            "n_labelled": len(self.labels),
            "n_unknown": len(self.unknown),
            "n_skipped_non_canonical": len(self.skipped_non_canonical),
            "labels": self.labels,
            "unknown": sorted(self.unknown),
            "skipped_non_canonical": sorted(self.skipped_non_canonical),
        }
        atomic_write_json(self.path, payload)


def _find_parked(session_dir: Path, gate: PlateGate) -> ParkedDetection | None:
    """The parked cars whose plate the passing tracks read, so that it is not
    attributed (and DVSA-labelled) onto every track that drove past them.
    Needs the per-image reads + track records; ``None`` when either file is
    absent or damaged."""
    entries = load_alpr_entries(session_dir)
    records: list[TrackRow] | None = read_json(SessionFiles(session_dir).data)
    if not entries or not records:
        return None
    # Every read that could be looked up must be clusterable.
    detection = detect_parked(
        entries, records, min_read_conf=min(PARKED_MIN_READ_CONF, gate.min_conf)
    )
    if detection.episodes:
        n_tracks = len({k[0] for k in detection.suppressed})
        print(
            f"[dvsa-label] parked-plate suppression: "
            f"{len(detection.episodes)} beacon(s); "
            f"{len(detection.suppressed)} reads across "
            f"{n_tracks} passing tracks re-anchored or dropped"
        )
    return detection


def _look_up(client: DvsaClient, requests_: list[_PlateRequest], harvest: _Harvest) -> Counter[str]:
    """Ask DVSA about each plate the harvest doesn't know yet, and bring the
    tracks of the others up to date. Returns how many of the lookups gave a
    ``"label"``, came back ``"unknown"`` or ``"failed"``."""
    # The plates that are in the file cost nothing, so the count is of
    # lookups, not of plates.
    n_lookups = sum(1 for r in requests_ if not harvest.knows(r.plate))
    made: Counter[str] = Counter()
    _report_lookups(0, n_lookups)
    for req in requests_:
        if harvest.knows(req.plate):
            # REPLACE the tracks rather than union: the request set is
            # recomputed in full from the current rollup each run, so a
            # plain re-run both picks up newly-surfaced tracks and scrubs
            # stale attributions (e.g. parked-beacon hosts suppressed by
            # the stationary-plate filter) from an older harvest.
            if req.plate in harvest.labels:
                harvest.labels[req.plate]["track_ids"] = sorted(set(req.track_ids))
            continue
        try:
            result = client.lookup_plate(req.plate)
        except Exception as exc:
            logger.error(
                "[dvsa-label] %s lookup failed: %s: %s",
                req.plate,
                type(exc).__name__,
                exc,
            )
            made["failed"] += 1
        else:
            if result is None:
                harvest.unknown.add(req.plate)
                made["unknown"] += 1
            else:
                harvest.labels[req.plate] = _result_to_json(result, req.plate_conf, req.track_ids)
                made["label"] += 1
            # Persist after every successful lookup so a SIGKILL doesn't
            # lose the work. Cheap -- the output is < 1 MB even for a
            # multi-day soak.
            harvest.save()
        _report_lookups(made.total(), n_lookups)  # a failed lookup is still one made
    return made


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = _build_parser().parse_args(argv)

    session_dir: Path = args.session_dir.resolve()
    files = SessionFiles(session_dir)

    if not files.alpr_by_track.exists():
        print(
            f"[dvsa-label] missing {files.alpr_by_track}; "
            f"run `streettracker alpr-run {session_dir}` first.",
            file=sys.stderr,
        )
        return 2

    if not args.config.exists():
        print(
            f"[dvsa-label] missing credentials at {args.config}. "
            f"Copy configs/dvsa.example.json to that path and fill it in.",
            file=sys.stderr,
        )
        return 2

    try:
        gate, conf_source = resolve_plate_gate(args.conf_threshold)
    except ValueError as exc:
        print(f"[dvsa-label] {exc}", file=sys.stderr)
        return 2
    # Cross-session plate support for the combined gate: every session's rollup
    # under the output root (the session's parent directory).
    support = load_plate_support(session_dir.parent) if gate.needs_support else None

    cfg = DvsaConfig.from_json_file(args.config)
    by_track: PlateRollup = require_json(files.alpr_by_track)
    requests_, skipped_non_canonical = _collect_plate_requests(
        by_track,
        gate,
        support=support,
        canonical_only=not args.include_non_canonical,
        detection=None if args.no_parked_suppression else _find_parked(session_dir, gate),
    )
    n_tracks_billed = sum(len(r.track_ids) for r in requests_)
    print(
        f"[dvsa-label] {len(requests_)} distinct plates passing the gate "
        f"({gate.describe()}; {conf_source}) across {n_tracks_billed} tracks"
        + (
            f"; skipping {len(skipped_non_canonical)} non-canonical "
            f"(use --include-non-canonical to query them)"
            if skipped_non_canonical
            else ""
        )
    )

    harvest = _Harvest.open(
        files,
        gate,
        n_plates=len(requests_),
        skipped_non_canonical=skipped_non_canonical,
        re_label=args.re_label,
    )
    n_orphaned = harvest.clear_orphans({r.plate for r in requests_})
    if n_orphaned:
        print(
            f"[dvsa-label] cleared track_ids on {n_orphaned} labelled "
            f"plate(s) with no remaining anchored tracks"
        )

    # A negative limit asks for nothing, so it costs nothing.
    in_scope = requests_[: max(args.limit, 0)] if args.limit else requests_
    made = _look_up(DvsaClient(cfg), in_scope, harvest)
    # Also when there was nothing to look up: the tracks may have changed, or
    # the list of skipped plates may have grown.
    harvest.save()
    print(
        f"[dvsa-label] wrote {harvest.path}: {len(harvest.labels)} labelled, "
        f"{len(harvest.unknown)} unknown, {len(harvest.skipped_non_canonical)} skipped "
        f"(non-canonical), {made['failed']} api errors "
        f"({made['label']} new labels + {made['unknown']} new unknown this run)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
