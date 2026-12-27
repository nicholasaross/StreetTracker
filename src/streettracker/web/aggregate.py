"""Cross-session showcase aggregation.

Pools the *plated* per-session vehicles produced by
:func:`streettracker.analysis.vehicles.build_vehicles` into one
:class:`ShowcaseCar` per physical car, keyed by canonical UK plate. This is
the read model the website renders.

Each car is classified by how it repeats (``kind``: different-day, same-day
or one-off) and keeps the pictures of every sighting. The pooling is built
from two pieces of the per-session aggregator:

* ``read_cars`` and ``group_cars``, the two halves of ``build_vehicles`` --
  per-session, DVSA-joined, fuzzy-clustered, canonical-only plated vehicles
  (their ``Vehicle.visits`` carry ``track_id`` + ``best_image``).
* ``_cluster_plates_by_similarity`` -- the cross-session canonical mapping so
  a 1-character OCR diff doesn't split one car across two sessions.

On top of that we join the *richer* DVSA fields (``primary_colour`` /
``fuel_type`` / ``engine_size_cc``) straight from each session's
``<session>_dvsa_labels.json`` -- they're harvested but not surfaced by the
``Vehicle`` dataclass.

The on-disk ``<session>_vehicles.json`` is deliberately ignored: several were
written before ``dvsa-label`` ran and carry zero make/model. We always rebuild
live, but only the sessions something changed for (:func:`_session_cars`): with
nothing kept, a rebuild reads every session's files, and that took 20 s of the
21 s the operator waited for a refresh (2026-12-26, 73 sessions).
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from streettracker.analysis.alpr.gate import (
    PlateGate,
    load_plate_support,
    plate_gate,
    plates_with_support,
)
from streettracker.analysis.track_results import load_by_track
from streettracker.analysis.vehicles import (
    FUZZY_RATIO_DEFAULT,
    SessionCars,
    _cluster_plates_by_similarity,
    car_files,
    group_cars,
    make_distinct_vehicle_checker,
    read_cars,
)
from streettracker.common.filememo import FileMemo, folder_stamp
from streettracker.common.records import ColourTrackRow, DvsaRow
from streettracker.common.session_files import SessionFiles
from streettracker.web.classify import classify_vehicle


def _as_dict(obj: Any) -> dict[str, Any]:
    """``dataclasses.asdict`` of a slotted dataclass, without its deep copies:
    for every car and sighting they took 0.5 s of each gallery page, against
    0.05 s for this (2026-12-26)."""
    return {name: getattr(obj, name) for name in obj.__slots__}


@dataclass(slots=True, frozen=True)
class ShowcaseImage:
    """One sighting's images, as **existence-checked**, server-relative URLs
    (``/images/<session>/<file>``; the server route maps them back to the
    session output dir).

    ``thumb`` is the smallest crop present on disk (tile -> hq -> the 4K main
    snap); ``full`` is the largest (4K main -> hq -> tile). ``thumb_small`` is
    True when ``thumb`` is a real small crop (tile/hq) rather than a downscaled
    4K snap -- the gallery prefers a ``thumb_small`` sighting for the card so a
    car that only appears in ``--only-main`` sessions (which ship the 4K snaps
    but no ``_hq``/tile crops) doesn't force a heavy 4K thumbnail when another
    sighting has a small one. Only files that exist are referenced, so the UI
    never shows a broken image."""

    session: str
    track_id: int
    time: str
    direction: str
    color: str
    thumb: str | None
    full: str | None
    thumb_small: bool

    def to_json_dict(self) -> dict[str, Any]:
        return _as_dict(self)


@dataclass(slots=True)
class ShowcaseCar:
    """One physical car, pooled across every session it appears in.

    ``kind`` says how it repeats, by local calendar date:
    ``different-day`` (a regular -- seen on >=2 calendar dates),
    ``same-day`` (>=2 sightings on one date), ``one-off`` (single sighting).
    """

    plate: str
    make: str | None
    model: str | None
    year: int | None
    make_model_source: str | None
    primary_colour: str | None
    fuel_type: str | None
    engine_size_cc: int | None
    n_visits: int
    n_sessions: int
    n_dates: int
    kind: str
    first_seen: str
    last_seen: str
    # Single best thumbnail for the gallery card: the smallest crop available
    # across all sightings (prefers a real small crop over a 4K snap). None
    # only if the car has no readable snap on disk.
    thumb: str | None = None
    directions: dict[str, int] = field(default_factory=dict)
    colors: dict[str, int] = field(default_factory=dict)
    # Confidence-weighted majority colour from the colour CNN (reads the 4K
    # snap; ``colour_source="cnn"``), pooled across this car's tracks. Far more
    # reliable than the low-res HSV ``colors`` histogram — the template prefers
    # it. None where no session carries a ``_colour_by_track.json`` for the car.
    cnn_colour: str | None = None
    plate_variants: list[str] = field(default_factory=list)
    # Behavioural bucket (analysis in web/classify.py): resident / ymca_staff /
    # visitor / brief / unclassified, with a certainty band, a 0..1 score, a
    # human justification, and the raw evidence numbers. ``classification_source``
    # is "inferred" here; the server flips it to "manual" when an operator
    # override in the metadata store wins at display time.
    classification: str = "unclassified"
    classification_certainty: str = "low"
    classification_score: float = 0.0
    classification_reason: str = ""
    classification_source: str = "inferred"
    classification_evidence: dict[str, Any] = field(default_factory=dict)
    # Parked-car stints from the stationary-beacon detector (one dict per
    # episode, see ``analysis.parked.ParkedEpisode.to_json_dict``):
    # windows where this car sat in view while its static plate was read
    # across passing tracks. Those reads are already excluded from
    # ``n_visits``/``images``; the episode documents the parked window.
    parked_episodes: list[dict[str, Any]] = field(default_factory=list)
    images: list[ShowcaseImage] = field(default_factory=list)

    def to_json_dict(self) -> dict[str, Any]:
        """The lists and dicts inside are the car's own: read-only."""
        d = _as_dict(self)
        d["images"] = [im.to_json_dict() for im in self.images]
        return d


_KIND_RANK = {"different-day": 0, "same-day": 1, "one-off": 2}


def discover_sessions(output_root: Path) -> list[Path]:
    """Return session dirs under ``output_root`` that carry a ``_data.json``.

    A session needs its per-track ``data.json`` for ``build_vehicles`` to read;
    in-progress sessions (snaps but no finalized data) are skipped. Sorted by
    name (chronological, since names are ``session_YYYYMMDD_HHMMSS``)."""
    if not output_root.is_dir():
        return []
    return sorted(d for d in output_root.iterdir() if d.is_dir() and SessionFiles(d).data.exists())


def list_session_images(session_dir: Path) -> frozenset[str]:
    """Names of the ``.jpg`` files directly inside ``session_dir``.

    One directory listing answers every "is this snap on disk?" question
    for the session. The showcase asks three per sighting; as individual
    ``stat`` calls that was ~130k of them and a quarter of its rebuild
    time. An unreadable or missing directory lists as empty."""
    try:
        with os.scandir(session_dir) as entries:
            return frozenset(e.name for e in entries if e.name.endswith(".jpg") and e.is_file())
    except OSError:
        return frozenset()


def _crop_names(prefix: str, track_id: int) -> tuple[str, str]:
    """A track's two small pictures: its tile and its HQ crop."""
    return f"{prefix}_{track_id}.jpg", f"{prefix}_{track_id}_hq.jpg"


def resolve_image_urls(
    output_root: Path,
    session: str,
    track_id: int,
    *,
    prefix: str = "vehicle",
    best_image: str | None = None,
    prefer_hq: bool = False,
    on_disk: Collection[str] | None = None,
) -> tuple[str | None, str | None, bool]:
    """Existence-checked ``(thumb, full, thumb_small)`` for one track's snaps.

    Sessions pulled with ``--only-main`` before 2026-10-04 ship the 4K
    ``_main_N.jpg`` snaps but not the ``_hq``/tile crops, so we check each
    candidate and only reference files that are actually on disk: ``thumb``
    is the smallest present (tile -> hq -> the 4K ``best_image``), ``full``
    the largest. ``thumb_small`` is True when ``thumb`` is a real small crop
    (not a downscaled 4K snap). ``prefer_hq`` puts the HQ crop (the tracker's
    largest, sharpest view of the car) ahead of the tile (its midpoint view).
    Shared with :mod:`streettracker.web.stats_speeds` (fastest-car thumbnails).

    ``on_disk`` is the session's image names from
    :func:`list_session_images`; pass it when resolving many tracks of one
    session. Without it each candidate is checked with its own ``stat``."""

    def _exists(name: str) -> bool:
        if on_disk is not None:
            return name in on_disk
        return (output_root / session / name).is_file()

    def _url(name: str | None) -> str | None:
        return f"/images/{session}/{name}" if name and _exists(name) else None

    tile, hq = (_url(name) for name in _crop_names(prefix, track_id))
    best = _url(best_image)
    small = (hq or tile) if prefer_hq else (tile or hq)
    return small or best, best or hq or tile, small is not None


def _image_urls(
    output_root: Path,
    session: str,
    visit: Any,
    *,
    on_disk: Collection[str] | None = None,
) -> ShowcaseImage:
    """Build a :class:`ShowcaseImage` for one sighting (gallery use)."""
    thumb, full, small = resolve_image_urls(
        output_root,
        session,
        visit.track_id,
        prefix=visit.asset_prefix or "vehicle",
        best_image=visit.best_image,  # 4K snap that produced the best ALPR read
        on_disk=on_disk,
    )
    return ShowcaseImage(
        session=session,
        track_id=visit.track_id,
        time=visit.time_start,
        direction=visit.direction,
        color=visit.color,
        thumb=thumb,
        full=full,
        thumb_small=small,
    )


def _new_pool_rec() -> dict[str, Any]:
    """A fresh per-canonical-plate accumulator for :func:`build_showcase`."""
    return {
        "make": None,
        "model": None,
        "year": None,
        "make_model_source": None,
        "sessions": set(),
        "dates": set(),
        "plates": set(),
        "directions": Counter(),
        "colors": Counter(),
        "cnn_colors": Counter(),
        "parked": [],
        "images": [],
        "trips": [],
    }


def _merge_pool_rec(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Fold ``src``'s accumulated data into ``dst`` (operator plate merge)."""
    for k in ("sessions", "dates", "plates"):
        dst[k].update(src[k])
    for k in ("directions", "colors", "cnn_colors"):
        dst[k].update(src[k])
    for k in ("parked", "images", "trips"):
        dst[k].extend(src[k])
    if dst["make"] is None and src["make"] is not None:
        for f in ("make", "model", "year", "make_model_source"):
            dst[f] = src[f]


def _apply_operator_merges(pool: dict[str, dict[str, Any]], merge_map: dict[str, str]) -> None:
    """Fold operator-merged cards into their target card, in place.

    ``merge_map`` maps a source plate (a card the operator declared is *really*
    another plate) to that target. Both ends are resolved through each card's
    full variant set, so a merge set on ANY OCR variant of a card (not just its
    current canonical) still folds the whole card -- important because the
    canonical spelling can shift as read frequencies change. Chains (A->B->C)
    resolve to the final target; self- and cyclic maps are ignored. A target
    that isn't yet a card is created. Used for OCR splits the automatic fuzzy
    clustering can't catch (2+ char misreads, or a DVSA-colour-conflict veto)."""
    # Any known plate string -> the pool card it belongs to. Canonical keys win
    # over variant strings (two-pass so a real key is never shadowed).
    where: dict[str, str] = {key: key for key in pool}
    for key, rec in pool.items():
        for p in rec["plates"]:
            where.setdefault(p, key)

    norm: dict[str, str] = {}
    for s, t in merge_map.items():
        su, tu = s.strip().upper(), t.strip().upper()
        if not su or not tu:
            continue
        sc, tc = where.get(su, su), where.get(tu, tu)
        if sc != tc:
            norm[sc] = tc
    if not norm:
        return

    def resolve(p: str) -> str:
        seen = {p}
        while p in norm:
            p = norm[p]
            if p in seen:  # cycle guard
                break
            seen.add(p)
        return p

    moves = {key: resolve(key) for key in list(pool)}
    for src_key, tgt in moves.items():
        if tgt == src_key:
            continue
        src_rec = pool.pop(src_key, None)
        if src_rec is None:
            continue
        tgt_rec = pool.setdefault(tgt, _new_pool_rec())
        tgt_rec["plates"].add(src_key)
        _merge_pool_rec(tgt_rec, src_rec)


@dataclass(slots=True, eq=False)
class _SessionRead:
    """What the gallery takes from one session's folder."""

    cars: SessionCars
    cnn_colours: dict[int, str]  # track id -> colour
    pictures: frozenset[str]  # those on disk, of the ones a card could show


@dataclass(slots=True, eq=False)
class _SessionCar:
    """One plated car of one session."""

    plate: str
    plate_conf: float
    seen: dict[str, Any]  # as :func:`_new_pool_rec`, for this session alone


def _read_session(session_dir: Path, gate: PlateGate) -> _SessionRead:
    """Depends on the session's own folder and on ``gate``, and on nothing
    else. That is what makes it safe to remember."""
    cars = read_cars(session_dir, gate, include_unread=False)
    tids = {visit.track_id for visit in cars.visits}
    colours: dict[int, ColourTrackRow] = load_by_track(SessionFiles(session_dir).colour_by_track)
    could_show = {read.image for read in cars.reads}
    for visit in cars.visits:
        could_show.update(_crop_names(visit.asset_prefix or "vehicle", visit.track_id))
    return _SessionRead(
        cars=cars,
        cnn_colours={
            tid: str(row["colour"])
            for tid, row in colours.items()
            if tid in tids and row.get("colour")  # confident tracks only
        },
        pictures=list_session_images(session_dir) & could_show,
    )


def _group_session(
    session_dir: Path, read: _SessionRead, supported: frozenset[str], fuzzy_ratio: int | None
) -> list[_SessionCar]:
    """The session's plated cars, given which of its plates have support."""
    out: list[_SessionCar] = []
    for v in group_cars(read.cars, supported, include_unread=False, fuzzy_ratio=fuzzy_ratio):
        if v.plate is None:  # never, without the unread ones
            continue
        seen = _new_pool_rec()
        seen["sessions"].add(session_dir.name)
        # Track every raw plate string folded in (this vehicle's plate + its
        # within-session fuzzy variants) so the DVSA extras join can match on
        # any of them.
        seen["plates"].update((v.plate, *(p for p, _c in v.plate_variants)))
        if v.make:
            seen["make"], seen["model"], seen["year"] = v.make, v.model, v.year
            seen["make_model_source"] = v.make_model_source
        seen["directions"].update(v.directions)
        seen["colors"].update(v.colors)
        seen["parked"].extend(v.parked_episodes)
        for visit in v.visits:
            seen["dates"].add(visit.time_start[:10])
            seen["images"].append(
                _image_urls(session_dir.parent, session_dir.name, visit, on_disk=read.pictures)
            )
            seen["trips"].append(
                (visit.time_start_unix, visit.time_end_unix, visit.direction, visit.time_start)
            )
            colour = read.cnn_colours.get(visit.track_id)
            if colour:
                seen["cnn_colors"][colour] += 1
        out.append(_SessionCar(v.plate, v.plate_conf or 0.0, seen))
    return out


# One session's part of the gallery comes in two steps, and each is remembered
# until something it was worked out from changes. Reading takes nearly all the
# time and depends on that session alone. Grouping is quick, and depends too on
# which of the session's plates the others have read.
_READ: FileMemo[_SessionRead] = FileMemo()
_GROUPED: FileMemo[list[_SessionCar]] = FileMemo()


def _session_files(session_dir: Path) -> list[Path]:
    """The files :func:`_read_session` reads. It also asks which pictures are
    there, which only the folder itself can tell."""
    return [*car_files(session_dir), SessionFiles(session_dir).colour_by_track]


def _session_cars(
    session_dir: Path, gate: PlateGate, supported: frozenset[str], fuzzy_ratio: int | None
) -> tuple[_SessionRead, list[_SessionCar]]:
    """A session's files and its plated cars, remembered: treat both as
    read-only."""
    read = _READ.get(
        str(session_dir),
        _session_files(session_dir),
        lambda: _read_session(session_dir, gate),
        given=(gate, folder_stamp(session_dir)),
    )
    # A new session changes the support of many plates. Only the ones this
    # session needs it for make a difference here.
    here = frozenset(p for r in read.cars.reads for p in r.needs if p in supported)
    grouped = _GROUPED.get(
        str(session_dir),
        (),
        lambda: _group_session(session_dir, read, here, fuzzy_ratio),
        given=(read, here, fuzzy_ratio),
    )
    return read, grouped


def build_showcase(
    output_root: Path,
    *,
    fuzzy_ratio: int | None = FUZZY_RATIO_DEFAULT,
    merge_map: dict[str, str] | None = None,
) -> list[ShowcaseCar]:
    """Build the cross-session showcase: one :class:`ShowcaseCar` per plate.

    Only plated (identified) cars are emitted -- unread tracks have no stable
    cross-session identity to key user metadata on. Cars are returned
    regulars-first (different-day, then same-day, then one-off; ties by visit
    count desc, then plate) so the gallery's natural order leads with the
    recurring vehicles.
    """
    # One plate gate (and its cross-session support) for every session.
    gate = plate_gate()
    support = load_plate_support(output_root) if gate.needs_support else None
    supported = plates_with_support(gate, support)

    found: list[_SessionCar] = []
    # The register's rows, for the colour, fuel type and engine size, which
    # the Vehicle dataclass drops.
    dvsa_rows: dict[str, DvsaRow] = {}
    for session_dir in discover_sessions(output_root):
        read, cars = _session_cars(session_dir, gate, supported, fuzzy_ratio)
        found.extend(cars)
        for plate, row in read.cars.dvsa_rows.items():
            if isinstance(row, dict):
                dvsa_rows.setdefault(plate, row)

    canonical = _canonical_plates(found, dvsa_rows, fuzzy_ratio)
    pool: dict[str, dict[str, Any]] = {}
    for car in found:
        key = canonical[car.plate]
        if key not in pool:
            pool[key] = _new_pool_rec()
        _merge_pool_rec(pool[key], car.seen)

    # Operator plate merges (e.g. SH69NJZ + SK59NJZ -> SK69NJZ) after automatic
    # clustering, for OCR splits fuzzy matching can't safely catch.
    if merge_map:
        _apply_operator_merges(pool, merge_map)

    out = [_showcase_car(plate, rec, dvsa_rows) for plate, rec in pool.items()]
    out.sort(key=lambda c: (_KIND_RANK[c.kind], -c.n_visits, c.plate))
    return out


def _canonical_plates(
    found: Iterable[_SessionCar],
    dvsa_rows: Mapping[str, DvsaRow],
    fuzzy_ratio: int | None,
) -> dict[str, str]:
    """Cross-session canonical map: collapse OCR variants of one physical plate
    seen in different sessions (the fuzzy logic ``group_cars`` uses in one).

    The DVSA-distinct veto keeps provably different registered vehicles
    (e.g. a red UP and a white GOLF one character apart) on separate cards.
    ``support`` (total sightings) is the primary canonical order so the plate
    the OCR reads MOST OFTEN anchors the card -- a one-off high-conf misread
    can't hijack the label from the real, frequently-read plate.
    """
    conf_by_plate: dict[str, float] = {}
    support_by_plate: Counter[str] = Counter()  # total sightings backing each spelling
    colours_by_plate: dict[str, Counter[str]] = {}
    for car in found:
        conf_by_plate[car.plate] = max(conf_by_plate.get(car.plate, 0.0), car.plate_conf)
        support_by_plate[car.plate] += len(car.seen["images"])
        colours_by_plate.setdefault(car.plate, Counter()).update(car.seen["colors"])
    if fuzzy_ratio is None:
        return {p: p for p in conf_by_plate}
    return _cluster_plates_by_similarity(
        list(conf_by_plate.items()),
        ratio=fuzzy_ratio,
        is_distinct=make_distinct_vehicle_checker(dvsa_rows, colours_by_plate),
        support=dict(support_by_plate),
    )


def _showcase_car(plate: str, rec: dict[str, Any], dvsa_rows: Mapping[str, DvsaRow]) -> ShowcaseCar:
    """The card of one pooled car."""
    images = sorted(rec["images"], key=lambda im: im.time)
    # Card thumbnail: prefer a sighting with a real small crop; otherwise
    # fall back to the earliest sighting's (possibly 4K) thumb.
    card_img = next((im for im in images if im.thumb_small), images[0] if images else None)
    n_visits = len(images)
    n_dates = len(rec["dates"])
    kind = "different-day" if n_dates >= 2 else "same-day" if n_visits >= 2 else "one-off"
    # DVSA extras: the canonical plate's row wins, else the first matching
    # raw plate among the folded-in strings (checked canonical-first).
    extras = cast("DvsaRow", {})  # none of the fields, unless a plate has a row
    for cand in (plate, *sorted(rec["plates"])):
        if cand in dvsa_rows:
            extras = dvsa_rows[cand]
            break
    # Make/model/year: prefer the DVSA row of the canonical plate -- the same
    # source `extras` uses for colour, so make and colour agree and a misread
    # variant's DVSA row (a different registered car) can't supply the make
    # (e.g. KV64FYH is a RENAULT CAPTUR, but a variant RV64FYH is a real VW
    # GOLF). Fall back to the pooled value (e.g. a CNN prediction) only when
    # no DVSA row backs this card.
    if extras.get("make"):
        make, model, year = extras.get("make"), extras.get("model"), extras.get("year")
        make_source: str | None = "dvsa"
    else:
        make, model, year = rec["make"], rec["model"], rec["year"]
        make_source = rec["make_model_source"]
    cls = classify_vehicle(rec["trips"], parked_episodes=rec["parked"])
    return ShowcaseCar(
        plate=plate,
        make=make,
        model=model,
        year=year,
        make_model_source=make_source,
        primary_colour=extras.get("primary_colour") or None,
        fuel_type=extras.get("fuel_type") or None,
        engine_size_cc=extras.get("engine_size_cc"),
        n_visits=n_visits,
        n_sessions=len(rec["sessions"]),
        n_dates=n_dates,
        kind=kind,
        first_seen=images[0].time if images else "",
        last_seen=images[-1].time if images else "",
        thumb=card_img.thumb if card_img else None,
        directions=dict(rec["directions"]),
        colors=dict(rec["colors"]),
        cnn_colour=(rec["cnn_colors"].most_common(1)[0][0] if rec["cnn_colors"] else None),
        plate_variants=sorted(p for p in rec["plates"] if p != plate),
        classification=cls.bucket,
        classification_certainty=cls.certainty,
        classification_score=cls.score,
        classification_reason=cls.reason,
        classification_evidence=cls.evidence,
        # Copies: the episodes belong to the remembered sessions.
        parked_episodes=deepcopy(sorted(rec["parked"], key=lambda e: e.get("first_seen") or "")),
        images=images,
    )
