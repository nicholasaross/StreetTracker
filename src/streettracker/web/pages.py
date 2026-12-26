"""What the showcase and the control panel share: pages made from templates,
the makes' logos in them, and a session's pictures."""

from __future__ import annotations

import contextlib
import re
from pathlib import Path
from typing import Any

import jinja2
from aiohttp import web

#: The makes' logos, one SVG each, named by the make's slug. They ship with the
#: package: Simple Icons (CC0) where it has the make, else drawn to match
#: (Mercedes-Benz, Land Rover, Alfa Romeo, Lexus, Jaguar, Cupra).
BRANDS_DIR = Path(__file__).resolve().parent / "static" / "brands"

JINJA: web.AppKey[jinja2.Environment] = web.AppKey("jinja", jinja2.Environment)
BRAND_SVGS: web.AppKey[dict[str, str]] = web.AppKey("brand_svgs", dict)

# A picture's name, ``<prefix>_<id>[_main_<n>|_hq].jpg``: word characters and
# one ``.jpg``. No path separators, no ``..``, nothing but a JPEG.
_PICTURE_NAME = re.compile(r"^[A-Za-z0-9_]+\.jpg$")


def set_up_pages(app: web.Application, package: str) -> jinja2.Environment:
    """Give ``app`` the logos and the templates in ``package``, and return the
    templates so the site can add its own filters."""
    app[BRAND_SVGS] = _load_brand_svgs()
    app[JINJA] = jinja2.Environment(
        loader=jinja2.PackageLoader(package, "templates"),
        autoescape=jinja2.select_autoescape(["html", "xml"]),
    )
    return app[JINJA]


def _load_brand_svgs() -> dict[str, str]:
    """``slug -> SVG markup`` for every logo.

    Read once, when the site starts, and written into the pages themselves. A
    logo then needs no request of its own, which a browser or an extension
    could block or cache."""
    out: dict[str, str] = {}
    if BRANDS_DIR.is_dir():
        for p in sorted(BRANDS_DIR.glob("*.svg")):
            with contextlib.suppress(OSError):
                out[p.stem] = p.read_text(encoding="utf-8")
    return out


def render(request: web.Request, template: str, **ctx: Any) -> web.Response:
    """The page ``template`` makes of ``ctx``.

    ``no-store``: a browser that kept the page would go on running its old
    scripts after a restart had brought new code. It covers the page only, so
    logos and pictures keep their own cache headers."""
    return web.Response(
        text=request.app[JINJA].get_template(template).render(**ctx),
        content_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


def picture(folder: Path, filename: str) -> web.FileResponse:
    """The picture ``filename`` in ``folder``; 404 for anything else there.

    Which folders may be asked for is for the site to check."""
    if not _PICTURE_NAME.match(filename):
        raise web.HTTPNotFound()
    folder = folder.resolve()
    path = (folder / filename).resolve()
    # Defence in depth on top of the name check and the one-segment route.
    if path.parent != folder or not path.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(path)
