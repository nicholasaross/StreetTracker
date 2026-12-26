"""HTTP surface of the showcase server, driven in-process with aiohttp's
``test_utils`` (no real socket; matches asyncio_mode=auto in pyproject).

Covers: the JSON API shape, metadata PUT persistence + validation, image
serving + its security guards (unknown session, non-jpg / data-file exposure),
and that the HTML pages render.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from dataclasses import asdict
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from streettracker.common.schema import TrackRecord
from streettracker.common.session_files import SessionFiles
from streettracker.web import server
from streettracker.web.aggregate import ShowcaseCar
from streettracker.web.server import _apply_make_override, _gather_meta, build_app

SESSION = "session_20260526_120000"
_FAKE_JPEG = b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9"


def _track(tid: int) -> TrackRecord:
    start = "2026-05-26T13:00:00+01:00"
    return TrackRecord(
        track_id=tid,
        class_id=2,
        class_name="car",
        time_start=start,
        time_end=start,
        time_start_unix=1_700_000_000.0,
        time_end_unix=1_700_000_006.0,
        time_start_s=0.0,
        time_end_s=6.0,
        duration_visible=6.0,
        direction="left to right",
        speed_px_s=100.0,
        color="white",
        lane="middle",
        avg_confidence=0.9,
        displacement_px=500.0,
        net_displacement_px=480.0,
        num_detections=30,
        asset_prefix="vehicle",
        main_snaps=[1],
    )


@pytest.fixture
def output_root(tmp_path: Path) -> Path:
    root = tmp_path / "output"
    d = root / SESSION
    d.mkdir(parents=True)
    (d / f"{SESSION}_data.json").write_text(json.dumps([asdict(_track(1))]))
    (d / f"{SESSION}_alpr_by_track.json").write_text(
        json.dumps(
            {
                "tracks": [
                    {
                        "track_id": 1,
                        "best_preferred": {
                            "track_id": 1,
                            "snap_index": 1,
                            "image": "vehicle_1_main_1.jpg",
                            "ocr_text": "AB12CDE",
                            "ocr_conf": 0.97,
                            "det_conf": 0.85,
                        },
                    }
                ]
            }
        )
    )
    (d / f"{SESSION}_dvsa_labels.json").write_text(
        json.dumps(
            {
                "labels": {
                    "AB12CDE": {
                        "make": "FORD",
                        "model": "FOCUS",
                        "year": 2018,
                        "primary_colour": "Blue",
                        "fuel_type": "Petrol",
                        "engine_size_cc": 1499,
                    }
                }
            }
        )
    )
    for fn in ("vehicle_1.jpg", "vehicle_1_hq.jpg", "vehicle_1_main_1.jpg"):
        (d / fn).write_bytes(_FAKE_JPEG)
    return root


@pytest.fixture
async def client(output_root: Path) -> AsyncIterator[TestClient]:
    app = build_app(output_root)
    async with TestClient(TestServer(app)) as c:
        yield c


# ----------------------------------------------------------------------
# JSON API


async def test_api_cars_lists_identified_car(client: TestClient) -> None:
    r = await client.get("/api/cars")
    assert r.status == 200
    cars = await r.json()
    assert len(cars) == 1
    c = cars[0]
    assert c["plate"] == "AB12CDE"
    assert c["make"] == "FORD"
    assert c["tagged"] is False
    assert c["meta"]["owner"] == ""


async def test_api_car_detail_and_404(client: TestClient) -> None:
    assert (await client.get("/api/cars/AB12CDE")).status == 200
    assert (await client.get("/api/cars/NOPLATE")).status == 404


async def test_put_metadata_persists(client: TestClient, output_root: Path) -> None:
    r = await client.put(
        "/api/cars/AB12CDE/metadata",
        json={"owner": "Shaun", "name": "My car", "favourite": True},
    )
    assert r.status == 200
    body = await r.json()
    assert body["meta"]["owner"] == "Shaun"
    assert body["tagged"] is True

    # Reflected on the next read...
    again = await (await client.get("/api/cars/AB12CDE")).json()
    assert again["meta"]["owner"] == "Shaun"
    assert again["tagged"] is True

    # ...and durably on disk.
    store = json.loads((output_root / "showcase_metadata.json").read_text())
    assert store["AB12CDE"]["owner"] == "Shaun"
    assert store["AB12CDE"]["favourite"] is True


async def test_put_make_override_wins_over_dvsa(client: TestClient) -> None:
    # AB12CDE has DVSA make FORD; an operator override must win on the card.
    r = await client.put("/api/cars/AB12CDE/metadata", json={"make_override": "DAF"})
    assert r.status == 200
    car = await (await client.get("/api/cars/AB12CDE")).json()
    assert car["make"] == "DAF"
    assert car["make_model_source"] == "manual"
    assert car["model"] is None and car["year"] is None
    assert car["meta"]["make_override"] == "DAF"
    assert car["tagged"] is True


async def test_put_make_hidden_suppresses_make(client: TestClient) -> None:
    r = await client.put("/api/cars/AB12CDE/metadata", json={"make_hidden": True})
    assert r.status == 200
    car = await (await client.get("/api/cars/AB12CDE")).json()
    assert car["make"] is None
    assert car["make_model_source"] == "hidden"
    assert car["meta"]["make_hidden"] is True


def test_apply_make_override_noop_keeps_make() -> None:
    d = {"make": "AUDI", "model": None, "year": None, "make_model_source": "dvsa"}
    _apply_make_override(d, {})
    assert d["make"] == "AUDI" and d["make_model_source"] == "dvsa"


def test_apply_make_override_hide_wins_over_override() -> None:
    d = {"make": "PORSCHE", "model": "911", "year": 2017, "make_model_source": "cnn"}
    _apply_make_override(d, {"make_hidden": True, "make_override": "DAF"})
    assert d["make"] is None and d["make_model_source"] == "hidden"


def test_gather_meta_follows_ocr_variant() -> None:
    # A tag set on a misread variant (SK69NJZ) surfaces on the canonical card
    # (SK59NJZ), while the canonical's own field (favourite) still wins.
    car = ShowcaseCar(
        plate="SK59NJZ",
        make=None,
        model=None,
        year=None,
        make_model_source=None,
        primary_colour=None,
        fuel_type=None,
        engine_size_cc=None,
        n_visits=1,
        n_sessions=1,
        n_dates=1,
        kind="one-off",
        first_seen="",
        last_seen="",
        plate_variants=["SK69NJZ"],
    )
    store = {
        "SK59NJZ": {"favourite": True},
        "SK69NJZ": {"name": "Our car", "owner": "Louise"},
    }
    raw = _gather_meta(car, store)
    assert raw["owner"] == "Louise"
    assert raw["name"] == "Our car"
    assert raw["favourite"] is True


async def test_put_metadata_unknown_plate_404(client: TestClient) -> None:
    r = await client.put("/api/cars/NOPLATE/metadata", json={"owner": "x"})
    assert r.status == 404


async def test_put_metadata_rejects_bad_json(client: TestClient) -> None:
    r = await client.put(
        "/api/cars/AB12CDE/metadata", data="{not json", headers={"Content-Type": "application/json"}
    )
    assert r.status == 400


async def test_put_metadata_rejects_non_object(client: TestClient) -> None:
    r = await client.put("/api/cars/AB12CDE/metadata", json=[1, 2, 3])
    assert r.status == 400


# ----------------------------------------------------------------------
# Image serving + guards


async def test_image_served(client: TestClient) -> None:
    r = await client.get(f"/images/{SESSION}/vehicle_1_hq.jpg")
    assert r.status == 200
    assert (await r.read()).startswith(b"\xff\xd8\xff")


async def test_image_unknown_session_404(client: TestClient) -> None:
    r = await client.get("/images/session_does_not_exist/vehicle_1_hq.jpg")
    assert r.status == 404


async def test_image_non_jpg_not_exposed(client: TestClient) -> None:
    # The data.json IS in the served dir; the .jpg-only regex must block it.
    r = await client.get(f"/images/{SESSION}/{SESSION}_data.json")
    assert r.status == 404


async def test_image_missing_jpg_404(client: TestClient) -> None:
    r = await client.get(f"/images/{SESSION}/vehicle_999.jpg")
    assert r.status == 404


async def test_image_of_a_session_not_loaded_yet_404(client: TestClient, output_root: Path) -> None:
    """On disk, but pulled since the last refresh."""
    (output_root / "session_20260601_120000").mkdir()
    (output_root / "session_20260601_120000" / "vehicle_1.jpg").write_bytes(_FAKE_JPEG)
    r = await client.get("/images/session_20260601_120000/vehicle_1.jpg")
    assert r.status == 404


async def test_image_route_serves_files_only(client: TestClient, output_root: Path) -> None:
    (output_root / SESSION / "vehicle_7.jpg").mkdir()
    (output_root / "secret.jpg").write_bytes(_FAKE_JPEG)
    for name in ("vehicle_7.jpg", "..%2Fsecret.jpg", "..%5Csecret.jpg", "vehicle_1.jpg%20"):
        assert (await client.get(f"/images/{SESSION}/{name}")).status == 404, name


# ----------------------------------------------------------------------
# HTML pages + refresh


@pytest.mark.parametrize("page", ["/", "/stats", "/people", "/schedule", "/car/AB12CDE"])
async def test_pages_are_html_that_is_never_cached(client: TestClient, page: str) -> None:
    r = await client.get(page)
    assert (r.status, r.headers["Content-Type"]) == (200, "text/html; charset=utf-8")
    assert r.headers["Cache-Control"] == "no-store"


async def test_stats_page_carries_every_logo(client: TestClient) -> None:
    html = await (await client.get("/stats")).text()
    logos = json.loads(html.split("const BRAND_SVG = ", 1)[1].split(";\n", 1)[0])
    folder = Path(server.__file__).parent / "static" / "brands"
    assert logos == {p.stem: p.read_text(encoding="utf-8") for p in folder.glob("*.svg")}
    assert len(logos) > 30 and list(logos) == sorted(logos)


async def test_gallery_carries_every_car_as_the_api_has_it(client: TestClient) -> None:
    """The page's script draws the cards from these rows, with the operator's
    tags and corrections in them (test_gallery_page.py looks at the cards)."""
    tag = {"owner": "Sam", "favourite": True, "make_override": "SEAT"}
    assert (await client.put("/api/cars/AB12CDE/metadata", json=tag)).status == 200
    html = await (await client.get("/")).text()
    fields = json.loads(html.split("const FIELDS = ", 1)[1].split(";\n", 1)[0])
    rows = json.loads(html.split("const CARS = ", 1)[1].split(".map(", 1)[0])

    cars = await (await client.get("/api/cars")).json()
    assert [dict(zip(fields, row, strict=True)) for row in rows] == [
        {f: car["meta"][f] if f in ("owner", "name", "favourite") else car[f] for f in fields}
        for car in cars
    ]
    assert rows[0][fields.index("make")] == "SEAT"
    assert "<b>1</b> identified cars" in html and "<b>1</b> tagged by you" in html


async def test_car_page_renders_and_404(client: TestClient) -> None:
    r = await client.get("/car/AB12CDE")
    assert r.status == 200
    assert "FORD" in await r.text()
    assert (await client.get("/car/NOPLATE")).status == 404


async def test_schedule_page_renders(client: TestClient) -> None:
    r = await client.get("/schedule")
    assert r.status == 200
    html = await r.text()
    # The chart script always renders; the timetable panel only when there are
    # enough recurring waves (the tiny test fixture shows the empty state).
    assert "renderScheduleChart" in html
    assert "class / session schedule" in html


async def test_refresh(client: TestClient) -> None:
    r = await client.post("/api/refresh")
    assert r.status == 200
    assert (await r.json())["cars"] == 1


async def test_header_shows_data_freshness_and_refresh(client: TestClient) -> None:
    # The base header carries the "data through" date (from the newest track,
    # 2026-05-26 in the fixture) and the refresh button/handler -- on every page.
    for path in ("/", "/stats", "/people", "/schedule"):
        html = await (await client.get(path)).text()
        assert "Data through" in html
        assert "26 May 2026" in html
        assert 'id="btn-refresh"' in html
        assert "refreshData" in html


async def test_status_and_stale_indicator(
    client: TestClient, output_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server, "_DISK_STATE_TTL_S", 0.0)  # look every time
    # Freshly aggregated -> nothing newer on disk, badge hidden.
    s = await (await client.get("/api/status")).json()
    assert s["stale"] is False
    assert s["stale_count"] == 0
    html = await (await client.get("/")).text()
    assert 'id="stale-badge"' in html  # present, rendered hidden

    # A newly pulled session lands on disk...
    new = "session_20260527_130000"
    d = output_root / new
    d.mkdir()
    (d / f"{new}_data.json").write_text(json.dumps([]))
    s2 = await (await client.get("/api/status")).json()
    assert s2["stale"] is True
    assert s2["stale_count"] == 1
    assert new in s2["sessions"]

    # ...and a refresh folds it in, clearing the indicator.
    await client.post("/api/refresh")
    s3 = await (await client.get("/api/status")).json()
    assert s3["stale"] is False


@pytest.mark.parametrize(
    "path",
    SessionFiles(Path(SESSION)).json_files(),
    ids=lambda path: path.name.removeprefix(SESSION),
)
def test_a_change_to_any_session_file_is_noticed(output_root: Path, path: Path) -> None:
    before = server._disk_state(output_root)
    (output_root / path).write_text('{"changed": true}')
    assert server._disk_state(output_root) != before


def test_a_new_picture_is_not_a_change(output_root: Path) -> None:
    before = server._disk_state(output_root)
    (output_root / SESSION / "vehicle_2_main_1.jpg").write_bytes(_FAKE_JPEG)
    assert server._disk_state(output_root) == before


async def test_pages_and_polls_share_one_look_at_the_disk(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    looks = 0
    real = server._disk_state

    def counted(root: Path) -> server._DiskState:
        nonlocal looks
        looks += 1
        return real(root)

    monkeypatch.setattr(server, "_disk_state", counted)
    replies = await asyncio.gather(*(client.get("/api/status") for _ in range(5)))
    replies.append(await client.get("/people"))
    assert [r.status for r in replies] == [200] * 6
    assert looks == 1

    # Once it is too old, the next caller looks again.
    monkeypatch.setattr(server, "_DISK_STATE_TTL_S", 0.0)
    await client.get("/api/status")
    assert looks == 2


async def test_a_refresh_discards_the_look_taken_before_it(
    client: TestClient, output_root: Path
) -> None:
    await client.get("/api/status")
    (output_root / SESSION / f"{SESSION}_people.json").write_text("{}")
    await client.post("/api/refresh")
    # Compared with the earlier look, the session would seem to have changed.
    assert (await (await client.get("/api/status")).json())["stale"] is False


async def test_the_server_answers_while_it_looks_at_the_disk(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    looking, answered = threading.Event(), threading.Event()

    def slow_look(root: Path) -> server._DiskState:
        looking.set()
        assert answered.wait(5), "nothing else was answered during the look"
        return {}

    monkeypatch.setattr(server, "_disk_state", slow_look)
    status = asyncio.create_task(client.get("/api/status"))
    assert await asyncio.to_thread(looking.wait, 5)
    assert (await client.get("/api/cars")).status == 200
    answered.set()
    assert (await status).status == 200


# ----------------------------------------------------------------------
# Bundled brand SVGs (/brand/{slug}.svg)


async def test_brand_svg_ford_bundled(client: TestClient) -> None:
    # Bundled with the package -- ships in src/streettracker/web/static/brands/.
    r = await client.get("/brand/ford.svg")
    assert r.status == 200
    assert r.content_type == "image/svg+xml"
    body = await r.read()
    assert body.lstrip().startswith(b"<svg")


async def test_brand_svg_mercedes_bundled(client: TestClient) -> None:
    # Hand-drawn fill-in for a brand Simple Icons doesn't cover. Same route.
    r = await client.get("/brand/mercedes.svg")
    assert r.status == 200
    assert r.content_type == "image/svg+xml"


async def test_brand_svg_unknown_make_404(client: TestClient) -> None:
    # Valid-shape slug, but no bundled SVG -- the template's monogram fallback
    # handles this; the route just 404s without surprises.
    r = await client.get("/brand/madeupcarbrand.svg")
    assert r.status == 404


async def test_brand_svg_invalid_slug_404(client: TestClient) -> None:
    # Bad shapes: rejected by the slug regex before any filesystem lookup.
    for bad in (
        "Ford.svg",  # uppercase letter
        "ford..svg",  # double dot
        "_ford.svg",  # leading underscore
        "ford .svg",  # space (URL-encoded)
        "a" * 33 + ".svg",  # too long (> _BRAND_MAX_SLUG)
    ):
        r = await client.get(f"/brand/{bad}")
        assert r.status == 404, f"{bad!r} should not be served"


async def test_brand_svg_path_traversal_rejected(client: TestClient) -> None:
    # Even if a hostile path-traversal segment somehow reached the handler,
    # the slug regex rejects anything with a slash or dot.
    r = await client.get("/brand/..%2Fetc.svg")
    assert r.status == 404
