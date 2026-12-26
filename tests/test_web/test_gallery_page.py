"""The gallery page in a real browser.

The page gets its cars as data, and its own script draws the cards, so only a
browser can tell whether a car shows up. Chrome or Edge runs without a window,
on a throwaway profile, and opens nothing but the test's own server. The tests
are skipped where neither is installed; GitHub's Ubuntu machines have Chrome.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from aiohttp import ClientSession, ClientWebSocketResponse
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from streettracker.common.session_files import SessionFiles
from streettracker.web import server
from streettracker.web.aggregate import ShowcaseCar


def _find_browser() -> str | None:
    on_path = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")
    found = [shutil.which(name) for name in on_path]
    for folder in (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)")):
        for exe in (
            "Google/Chrome/Application/chrome.exe",
            "Microsoft/Edge/Application/msedge.exe",
        ):
            if folder and (path := Path(folder, exe)).is_file():
                found.append(str(path))
    return next((path for path in found if path), None)


BROWSER = _find_browser()
pytestmark = pytest.mark.skipif(BROWSER is None, reason="needs Chrome or Edge")

_WAIT_S = 15.0  # for anything the browser does; it normally takes milliseconds


class _Page:
    """A browser tab, driven over the browser's debugging protocol."""

    def __init__(self, ws: ClientWebSocketResponse) -> None:
        self._ws = ws
        self._sent = 0
        self.errors: list[Any] = []

    async def send(self, method: str, **params: Any) -> dict[str, Any]:
        self._sent += 1
        await self._ws.send_json({"id": self._sent, "method": method, "params": params})
        while (reply := await self._ws.receive_json(timeout=_WAIT_S)).get("id") != self._sent:
            if reply["method"] == "Runtime.exceptionThrown":
                self.errors.append(reply["params"]["exceptionDetails"])
        assert "error" not in reply, reply
        return reply["result"]

    async def load(self, method: str, **params: Any) -> None:
        """Send a command that loads a page, and wait until that page is there."""
        await self.js("window.old = true")
        await self.send(method, **params)
        await self.until("!window.old && document.readyState === 'complete'")

    async def js(self, code: str) -> Any:
        reply = await self.send(
            "Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True
        )
        assert "exceptionDetails" not in reply, reply["exceptionDetails"]
        return reply["result"].get("value")

    async def until(self, condition: str) -> None:
        deadline = time.monotonic() + _WAIT_S
        while not await self.js(condition):
            assert time.monotonic() < deadline, f"never came true: {condition}"
            await asyncio.sleep(0.02)

    async def shown(self, where: str = "grid") -> list[str]:
        """The plates on the cards drawn in the grid or the rail, in order."""
        plates = f"[...document.querySelectorAll('#{where} .plate')].map(e => e.textContent)"
        return await self.js(plates)


SESSION = "session_20260601_080000"


def _car(n: int) -> ShowcaseCar:
    """Car ``n`` of 250, in the gallery's order: 120 regulars, then the rest.
    The residents are the last 50, so none has a card at first."""
    regular = n < 120
    buckets = ("ymca_staff", "visitor", "brief", "unclassified")
    return ShowcaseCar(
        plate=f"AB12{chr(65 + n // 26)}{chr(65 + n % 26)}E",
        make="FORD" if regular else None,
        model=f"MODEL {n}" if regular else None,
        year=2018 if regular else None,
        make_model_source="dvsa" if regular else None,
        primary_colour="Blue" if regular else None,
        fuel_type=None,
        engine_size_cc=None,
        n_visits=5 if regular else 1,
        n_sessions=1,
        n_dates=2 if regular else 1,
        kind="different-day" if regular else "one-off",
        first_seen="",
        last_seen="",
        thumb=f"/images/{SESSION}/vehicle_{n}.jpg" if regular else None,
        classification="resident" if n >= 200 else buckets[n % 4],
        classification_certainty="high",
    )


CARS = [_car(n) for n in range(250)]
PLATES = [car.plate for car in CARS]
PHOTOS = [(60, 140), (100, 100), (150, 50)]  # of the first cars; the others' are missing


@pytest.fixture
async def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[TestClient]:
    monkeypatch.setattr(server, "build_showcase", lambda *_args, **_kwargs: CARS)
    session = SessionFiles(tmp_path / SESSION)
    session.session_dir.mkdir()
    session.data.write_text("[]")  # the site serves pictures of sessions only
    for n, size in enumerate(PHOTOS):
        Image.new("RGB", size).save(session.session_dir / f"vehicle_{n}.jpg")
    async with TestClient(TestServer(server.build_app(tmp_path))) as client:
        tags = {
            PLATES[0]: {"owner": "</script><b>Sam</b>"},
            PLATES[3]: {"favourite": True},
            PLATES[240]: {"favourite": True, "name": "The Bus"},
        }
        for plate, tag in tags.items():
            assert (await client.put(f"/api/cars/{plate}/metadata", json=tag)).status == 200
        yield client


@pytest.fixture
async def page(site: TestClient) -> AsyncIterator[_Page]:
    """The gallery, just opened."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        flags = ["--headless=new", "--window-size=1280,900", "--disable-gpu", "--no-first-run"]
        flags += ["--disable-extensions", "--disable-sync", "--disable-background-networking"]
        if getattr(os, "geteuid", lambda: 1)() == 0:  # as in a container
            flags.append("--no-sandbox")  # without it Chrome refuses to run as root
        browser = subprocess.Popen(
            [str(BROWSER), *flags, "--remote-debugging-port=0", f"--user-data-dir={profile}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            async with (
                ClientSession() as http,
                http.ws_connect(
                    await _tab_address(http, browser, Path(profile)), max_msg_size=0
                ) as ws,
            ):
                page = _Page(ws)
                await page.send("Runtime.enable")  # reports the page's errors
                await page.load("Page.navigate", url=str(site.make_url("/")))
                yield page
                await page.send("Browser.close")
            browser.wait(_WAIT_S)
            assert page.errors == []
        finally:
            browser.kill()
            browser.wait()


async def _tab_address(http: ClientSession, browser: subprocess.Popen, profile: Path) -> str:
    """Where to reach the browser's tab, once it is up."""
    port_file = profile / "DevToolsActivePort"
    deadline = time.monotonic() + _WAIT_S
    while time.monotonic() < deadline:
        assert browser.poll() is None, "the browser stopped by itself"
        port = ""
        with contextlib.suppress(OSError):  # not there yet, or being written
            port = port_file.read_text().partition("\n")[0]
        if port:
            async with http.get(f"http://127.0.0.1:{port}/json") as reply:
                for tab in await reply.json():
                    if tab["type"] == "page":
                        return tab["webSocketDebuggerUrl"]
        await asyncio.sleep(0.02)
    raise AssertionError("the browser did not start")


async def test_cards_are_drawn_as_the_page_is_scrolled(page: _Page) -> None:
    assert await page.shown() == PLATES[:100]
    assert await page.shown("rail") == PLATES[:100]

    await page.until("(scrollTo(0, document.body.scrollHeight), grid.box.children.length >= 250)")
    assert await page.shown() == PLATES
    assert await page.shown("rail") == PLATES[:100]  # it scrolls by itself

    await page.until("(rail.scrollTo(rail.scrollWidth, 0), rail.children.length >= 120)")
    assert await page.shown("rail") == PLATES[:120]


async def test_search_and_filters_cover_cars_without_a_card(page: _Page, site: TestClient) -> None:
    cars = await (await site.get("/api/cars")).json()
    assert [car["plate"] for car in cars] == PLATES
    chips = {
        "regulars": lambda car: car["kind"] == "different-day",
        "resident": lambda car: car["classification"] == "resident",
        "ymca_staff": lambda car: car["classification"] == "ymca_staff",
        "visitor": lambda car: car["classification"] == "visitor",
        "favourites": lambda car: car["meta"]["favourite"],
        "tagged": lambda car: car["tagged"],
        "all": lambda car: True,
    }
    assert len(chips) == await page.js("document.querySelectorAll('.chip').length")
    for chip, wanted in chips.items():
        await page.js(f"document.querySelector('.chip[data-filter={chip}]').click()")
        assert await page.shown() == [c["plate"] for c in cars if wanted(c)][:100], chip

    empty = "!document.getElementById('empty').classList.contains('hidden')"
    for text, found in {
        PLATES[249].lower(): [249],
        " model 117 ": [117],
        "the bus": [240],
        "sam": [0],
        "nothing like it": [],
    }.items():
        typed = f"search.value = {json.dumps(text)}; search.dispatchEvent(new Event('input'))"
        await page.js(typed)
        assert await page.shown() == [PLATES[n] for n in found], text
        assert await page.js(empty) == (not found)


async def test_a_card_shows_its_car(page: _Page) -> None:
    def card(n: int) -> str:
        return (
            f"(card => [card.getAttribute('href'), card.querySelector('img')?.alt ?? null,"
            f" ...[...card.querySelectorAll('.badge, .plate, .mm, .sub')].map(e => e.textContent)])"
            f"(drawCard(CARS[{n}]))"
        )

    assert await page.js(card(0)) == [
        f"/car/{PLATES[0]}",
        PLATES[0],
        "🏋 YMCA staff · high",
        "★ Regular ×5",
        "</script><b>Sam</b>",
        PLATES[0],
        "FORD MODEL 0",
        "2018 · Blue · 5 sightings",
    ]
    assert await page.js(card(123)) == [
        f"/car/{PLATES[123]}",
        None,
        PLATES[123],
        "unidentified make",
        "colour ? · 1 sighting",
    ]


async def test_every_picture_has_the_same_size(page: _Page) -> None:
    """A tall photo used to stretch its card, and with it the whole row."""
    loaded = "[...document.querySelectorAll('#grid img')].filter(img => img.naturalWidth).length"
    await page.until(f"{loaded} === {len(PHOTOS)}")
    size = "(({width, height}) => [Math.round(width), Math.round(height)])"
    sizes = (
        f"[...document.querySelectorAll('#grid %s')].map(e => {size}(e.getBoundingClientRect()))"
    )
    boxes = await page.js(sizes % ".thumb")
    width, height = boxes[0]
    assert boxes == [[width, height]] * 100
    assert height == pytest.approx(width * 3 / 4, abs=1)
    assert (await page.js(sizes % "img"))[: len(PHOTOS)] == boxes[: len(PHOTOS)]  # and fills it


async def test_a_star_is_saved_and_shows_on_both_cards_of_a_car(
    page: _Page, site: TestClient
) -> None:
    async def saved() -> bool:
        return (await (await site.get(f"/api/cars/{PLATES[0]}")).json())["meta"]["favourite"]

    def star(where: str) -> str:
        return f"document.querySelector('#{where} .star')"

    on = " && ".join(f"{star(where)}.classList.contains('on')" for where in ("rail", "grid"))
    assert not await saved()
    await page.js(f"{star('rail')}.click()")
    await page.until(on)
    assert await saved()
    assert await page.js("location.pathname") == "/"  # the star sits on a link

    # Under Favourites, a car goes as soon as its star does.
    await page.js("document.querySelector('.chip[data-filter=favourites]').click()")
    assert await page.shown() == [PLATES[0], PLATES[3], PLATES[240]]
    await page.js(f"{star('grid')}.click()")
    await page.until("grid.box.children.length < 3")
    assert await page.shown() == [PLATES[3], PLATES[240]]
    assert not await page.js(f"{star('rail')}.classList.contains('on')")
    assert not await saved()


async def test_reload_comes_back_to_the_same_place(page: _Page) -> None:
    """So does Back, when the browser didn't keep the page. The script has to
    draw as many cards as there were: on a shorter page the browser gives up."""
    await page.until("(scrollTo(0, document.body.scrollHeight), grid.box.children.length >= 250)")
    place = await page.js("(grid.box.children[220].scrollIntoView(), scrollY)")
    await page.load("Page.reload")
    await page.until(f"Math.abs(scrollY - {place}) < 1")
    assert await page.shown() == PLATES
