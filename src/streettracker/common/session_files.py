"""Where each of a session's files lives.

A session is one directory, ``<output root>/<label>/``, and every file the
tracker or an enrichment command writes about it is named
``<label>_<suffix>`` inside that directory. :class:`SessionFiles` spells
those names once, so readers and writers can't drift apart on a suffix.

It also says once what each file holds (the types are in
:mod:`~streettracker.common.records`), and a file is read and written through
its path: ``files.alpr.read([])`` is a list of :class:`PlateReadRow`, and
``files.people.write(...)`` takes a :class:`PeopleFile` and nothing else. The
three files whose fields no code reads have no type of their own.

The property list doubles as an index of the per-session artefacts; the
format of each is described where it is written (and in
``docs/session_files.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from streettracker.common.fileio import JsonFile, JsonLines
from streettracker.common.records import (
    BodyTypeByTrack,
    BodyTypeSnapRow,
    ColourByTrack,
    ColourSnapRow,
    DvsaLabels,
    IREventRow,
    MakeByTrack,
    MakeSnapRow,
    MetaRow,
    PeopleFile,
    PlateReadRow,
    PlateRollup,
    PlateStamps,
    TrackRow,
    TrajectoryRow,
    VehicleBoxes,
)

P = TypeVar("P", bound=Path)


@dataclass(frozen=True, slots=True)
class SessionFiles:
    """Paths of one session's files. Nothing here touches the disk."""

    session_dir: Path

    @property
    def label(self) -> str:
        """The session label, e.g. ``session_20261004_095219``."""
        return self.session_dir.name

    def _file(self, suffix: str) -> Path:
        return self.session_dir / f"{self.session_dir.name}{suffix}"

    # --- written by the tracker (device runtime) ---------------------------

    @property
    def events(self) -> JsonLines[TrackRow]:
        """One finalised track per line, appended live (crash-safe)."""
        return JsonLines(self._file("_events.jsonl"))

    @property
    def ir_events(self) -> JsonLines[IREventRow]:
        """IR-mode start/end transitions, appended live."""
        return JsonLines(self._file("_ir_events.jsonl"))

    @property
    def trajectories(self) -> JsonLines[TrajectoryRow]:
        """One thinned bbox trajectory per kept track (since 2026-10-04)."""
        return JsonLines(self._file("_trajectories.jsonl"))

    @property
    def data(self) -> JsonFile[list[TrackRow]]:
        """Every track record as one array; written at a clean shutdown."""
        return JsonFile(self._file("_data.json"))

    @property
    def meta(self) -> JsonFile[MetaRow]:
        """Session metadata, IR periods and snap statistics."""
        return JsonFile(self._file("_meta.json"))

    @property
    def hourly(self) -> JsonFile[dict[str, Any]]:
        """Per-hour rollup."""
        return JsonFile(self._file("_hourly.json"))

    @property
    def summary_html(self) -> Path:
        """The session's dashboard page."""
        return self._file("_summary.html")

    # --- plate reading (alpr-run and friends) ------------------------------

    @property
    def alpr(self) -> JsonFile[list[PlateReadRow]]:
        """Per-image plate reads."""
        return JsonFile(self._file("_alpr.json"))

    @property
    def alpr_by_track(self) -> JsonFile[PlateRollup]:
        """Per-track rollup of the plate reads (best read per track)."""
        return JsonFile(self._file("_alpr_by_track.json"))

    @property
    def static_plates(self) -> JsonFile[PlateStamps]:
        """Static-plate spots plus the stamps recording how ALPR was run."""
        return JsonFile(self._file("_static_plates.json"))

    # --- vehicle enrichment ------------------------------------------------

    @property
    def dvsa_labels(self) -> JsonFile[DvsaLabels]:
        """DVSA make/model/year per plate (dvsa-label)."""
        return JsonFile(self._file("_dvsa_labels.json"))

    @property
    def vehicles(self) -> JsonFile[list[dict[str, Any]]]:
        """Per-vehicle aggregation (vehicles)."""
        return JsonFile(self._file("_vehicles.json"))

    @property
    def vehicle_boxes(self) -> JsonFile[VehicleBoxes]:
        """Cache of full-frame vehicle boxes per 4K snap."""
        return JsonFile(self._file("_vehicle_boxes.json"))

    @property
    def stationary_vehicles(self) -> JsonFile[dict[str, Any]]:
        """Vehicles found stopped in the road, which the CNN commands
        refuse as a passing car's crop."""
        return JsonFile(self._file("_stationary_vehicles.json"))

    @property
    def makemodel(self) -> JsonFile[list[MakeSnapRow]]:
        """Per-image make predictions (makemodel)."""
        return JsonFile(self._file("_makemodel.json"))

    @property
    def makemodel_by_track(self) -> JsonFile[MakeByTrack]:
        """Per-track make prediction."""
        return JsonFile(self._file("_makemodel_by_track.json"))

    @property
    def bodytype(self) -> JsonFile[list[BodyTypeSnapRow]]:
        """Per-image body-type predictions (bodytype)."""
        return JsonFile(self._file("_bodytype.json"))

    @property
    def bodytype_by_track(self) -> JsonFile[BodyTypeByTrack]:
        """Per-track body type."""
        return JsonFile(self._file("_bodytype_by_track.json"))

    @property
    def colour(self) -> JsonFile[list[ColourSnapRow]]:
        """Per-image colour predictions (colour)."""
        return JsonFile(self._file("_colour.json"))

    @property
    def colour_by_track(self) -> JsonFile[ColourByTrack]:
        """Per-track colour."""
        return JsonFile(self._file("_colour_by_track.json"))

    # --- people enrichment -------------------------------------------------

    @property
    def people(self) -> JsonFile[PeopleFile]:
        """Per-person-track activity (people)."""
        return JsonFile(self._file("_people.json"))

    # --- all of them -------------------------------------------------------

    def json_files(self) -> list[Path]:
        """Every ``.json`` file named above, whether or not it exists.

        To see whether a session has changed, look at these. Listing the
        directory instead means reading the names of tens of thousands of
        pictures.
        """
        paths = (getattr(self, name) for name in _PATH_NAMES)
        return [path for path in paths if path.suffix == ".json"]


def existing_file(path: P) -> P | None:
    """The file at ``path``, one of :class:`SessionFiles`' paths, or the file
    standing in for it in a renamed folder. ``None`` if there is neither.

    A session folder copied or renamed by hand keeps the old label in its file
    names. The commands that accept such a folder take the first file with the
    same suffix, whatever its label."""
    if path.exists():
        return path
    suffix = path.name.removeprefix(path.parent.name)
    return min(path.parent.glob(f"*{suffix}"), default=None)


# Taken from the class, so a file added above can't be left out of the list.
_PATH_NAMES = tuple(
    name
    for name, value in vars(SessionFiles).items()
    if isinstance(value, property) and name != "label"
)
