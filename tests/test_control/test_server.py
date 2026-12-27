"""HTTP surface of the control panel, driven in-process with aiohttp's
``test_utils`` (no real socket, matching asyncio_mode=auto).

Background pollers are disabled (``background=False``) so tests never shell out
to ``ssh``; the eager local scan populates state from tmp fixtures.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp.test_utils import TestClient, TestServer

from streettracker.cli.pull import RemoteInventory
from streettracker.control import playbooks, server
from streettracker.control.orin import OrinStatus

SESSION = "session_20260526_120000"
_JPEG = b"\xff\xd8\xff\xe0FAKE\xff\xd9"


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Path]:
    out = tmp_path / "output"
    d = out / SESSION
    d.mkdir(parents=True)
    (d / f"{SESSION}_data.json").write_text(
        json.dumps(
            [{"track_id": 1, "class_name": "car", "time_start_unix": 1.0, "time_end_unix": 7.0}]
        )
    )
    (d / f"{SESSION}_meta.json").write_text(
        json.dumps({"session_label": SESSION, "session_start_unix": 0.0})
    )
    (d / "vehicle_1_main_1.jpg").write_bytes(_JPEG)

    runs = tmp_path / "runs"
    cd = runs / "uk_crops_0614_512"
    cd.mkdir(parents=True)
    (cd / "manifest.json").write_text(
        json.dumps(
            {
                "makes": ["FORD"],
                "samples": [{"path": "FORD/a.jpg", "make": "FORD", "car": "AB12CDE"}],
            }
        )
    )

    model = tmp_path / "makemodel_b0.pt"
    model.write_bytes(b"x")
    (tmp_path / "makemodel_b0.meta.json").write_text(
        json.dumps(
            {"arch": "efficientnet_b5", "input_size": 456, "n_makes": 36, "val_make_top1": 0.402}
        )
    )
    return {"out": out, "runs": runs, "model": model}


@pytest.fixture
async def client(env: dict[str, Path]) -> AsyncIterator[TestClient]:
    app = server.build_app(
        env["out"],
        runs_dir=env["runs"],
        model_path=env["model"],
        background=False,
        orin_host="orin.invalid",  # no such host: by default it is the live one
    )
    async with TestClient(TestServer(app)) as c:
        yield c


def test_startup_line_counts_the_snaps_on_disk(env: dict[str, Path]) -> None:
    """It asked for a total that doesn't exist, so it always said 0 snaps."""
    (env["out"] / SESSION / "person_2_main_1.jpg").write_bytes(_JPEG)
    (env["out"] / SESSION / "person_2_main_2.jpg").write_bytes(_JPEG)
    app = server.build_app(
        env["out"], runs_dir=env["runs"], model_path=env["model"], background=False
    )
    line = server._startup_line(app[server.STATE].local["totals"], "user@orin")
    assert line == "[control] 1 local sessions, 1 vehicle + 2 people snaps; Orin user@orin"


async def test_dashboard_names_only_playbooks_that_exist(client: TestClient) -> None:
    """Each recommendation card points at a playbook, by name."""
    page = await (await client.get("/")).text()
    named = re.findall(r'recCard\(rec\.\w+, "[^"]+", "([^"]+)"', page)
    assert named == ["build-train", "promote"]
    assert set(named) <= set(playbooks.PLAYBOOKS)
    assert "Phase 2" not in page


async def test_status_shape(client: TestClient) -> None:
    r = await client.get("/api/status")
    assert r.status == 200
    body = await r.json()
    assert body["orin"] is None  # no poll ran
    assert body["is_local"] is True  # test client is loopback
    assert len(body["local"]["sessions"]) == 1
    assert body["local"]["totals"]["n_cars"] == 1
    assert body["local"]["model"]["val_make_top1"] == 0.402
    assert body["local"]["corpus"]["n_crops"] == 1


async def test_dashboard_renders(client: TestClient) -> None:
    r = await client.get("/")
    assert r.status == 200
    html = await r.text()
    assert "StreetTracker Control" in html
    assert SESSION in html
    assert 'href="/training"' in html  # nav link to the training page


async def test_training_page_renders(client: TestClient) -> None:
    r = await client.get("/training")
    assert r.status == 200
    html = await r.text()
    assert "StreetTracker Control" in html
    assert "renderTraining" in html  # the training page's renderer
    assert 'href="/training"' in html


async def test_sessions_corpus_model_endpoints(client: TestClient) -> None:
    sessions = await (await client.get("/api/sessions")).json()
    assert sessions[0]["label"] == SESSION
    corpus = await (await client.get("/api/corpus")).json()
    assert corpus["name"] == "uk_crops_0614_512"
    model = await (await client.get("/api/model")).json()
    assert model["arch"] == "efficientnet_b5"


async def test_image_served_and_guarded(client: TestClient) -> None:
    ok = await client.get(f"/images/{SESSION}/vehicle_1_main_1.jpg")
    assert ok.status == 200
    assert (await ok.read()).startswith(b"\xff\xd8\xff")
    # unknown session (valid shape) -> 404
    assert (await client.get("/images/session_99999999_999999/vehicle_1_main_1.jpg")).status == 404
    # bad-shape session -> 404
    assert (await client.get("/images/etc/vehicle_1_main_1.jpg")).status == 404
    # non-jpg in the served dir -> 404 (the data.json must not leak)
    assert (await client.get(f"/images/{SESSION}/{SESSION}_data.json")).status == 404


async def test_image_route_serves_files_only(client: TestClient, env: dict[str, Path]) -> None:
    (env["out"] / SESSION / "vehicle_7.jpg").mkdir()
    (env["out"] / "secret.jpg").write_bytes(_JPEG)
    for name in ("vehicle_7.jpg", "..%2Fsecret.jpg", "..%5Csecret.jpg", "vehicle_1_main_1.jpg%20"):
        assert (await client.get(f"/images/{SESSION}/{name}")).status == 404, name


async def test_image_of_a_session_still_arriving(client: TestClient, env: dict[str, Path]) -> None:
    """The panel shows a session as soon as its folder is there."""
    folder = env["out"] / "session_20260601_120000"
    folder.mkdir()
    (folder / "vehicle_1.jpg").write_bytes(_JPEG)
    assert (await client.get(f"/images/{folder.name}/vehicle_1.jpg")).status == 200


@pytest.mark.parametrize("page", ["/", "/training"])
async def test_pages_are_html_that_is_never_cached(client: TestClient, page: str) -> None:
    r = await client.get(page)
    assert (r.status, r.headers["Content-Type"]) == (200, "text/html; charset=utf-8")
    assert r.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize("page", ["/", "/training"])
async def test_pages_carry_every_logo(client: TestClient, page: str) -> None:
    import streettracker.web

    html = await (await client.get(page)).text()
    logos = json.loads(html.split("const BRAND_SVG = ", 1)[1].split(";\n", 1)[0])
    folder = Path(streettracker.web.__file__).parent / "static" / "brands"
    assert logos == {p.stem: p.read_text(encoding="utf-8") for p in folder.glob("*.svg")}
    assert len(logos) > 30 and list(logos) == sorted(logos)


async def test_pull_preview(client: TestClient) -> None:
    inv = RemoteInventory(bytes=50 * 1024 * 1024, files=20, main_snaps=18)
    with patch("streettracker.control.orin.pull_preview", return_value=inv):
        r = await client.get(f"/api/pull-preview/{SESSION}")
    assert r.status == 200
    body = await r.json()
    assert body["bytes"] == 50 * 1024 * 1024
    assert body["main_snaps"] == 18
    assert body["est_seconds"] > 0


async def test_pull_preview_bad_session_400(client: TestClient) -> None:
    assert (await client.get("/api/pull-preview/not-a-session")).status == 400


async def test_refresh_localhost_only(client: TestClient) -> None:
    # The test client is loopback -> allowed. Patch the snapshot calls so no ssh.
    with (
        patch("streettracker.control.server._State.refresh_orin"),
        patch("streettracker.control.server._State.refresh_local"),
    ):
        r = await client.post("/api/refresh")
    assert r.status == 200


async def test_refresh_rejected_from_non_local(client: TestClient) -> None:
    with patch("streettracker.control.server._is_local", return_value=False):
        r = await client.post("/api/refresh")
    assert r.status == 403


def test_is_local_classification() -> None:
    assert server._is_local(SimpleNamespace(remote="127.0.0.1")) is True
    assert server._is_local(SimpleNamespace(remote="::1")) is True
    assert server._is_local(SimpleNamespace(remote="10.0.0.5")) is False
    assert server._is_local(SimpleNamespace(remote=None)) is False


# ----------------------------------------------------------------------
# Jobs: the routes are tested without spawning real subprocesses.


async def test_status_and_list_include_jobs(client: TestClient) -> None:
    body = await (await client.get("/api/status")).json()
    assert body["jobs"] == []
    assert await (await client.get("/api/jobs")).json() == []
    assert (await client.get("/api/jobs/nope")).status == 404


async def test_submit_job_rejects_disallowed_kind(client: TestClient) -> None:
    r = await client.post("/api/jobs", json={"kind": "rm-rf", "args": []})
    assert r.status == 400


async def test_submit_job_rejects_non_list_args(client: TestClient) -> None:
    r = await client.post("/api/jobs", json={"kind": "pull", "args": "notalist"})
    assert r.status == 400


async def test_submit_job_dispatches_allowed_kind(client: TestClient) -> None:
    # Patch submit so the route is exercised without launching `uv run`.
    fake = SimpleNamespace(snapshot=lambda: {"id": "abc", "kind": "pull", "status": "queued"})
    with patch("streettracker.control.server.jobs.JobRunner.submit", return_value=fake) as m:
        r = await client.post(
            "/api/jobs", json={"kind": "pull", "args": ["--session", "session_x"]}
        )
    assert r.status == 200
    assert (await r.json())["id"] == "abc"
    spec = m.call_args.args[0]
    assert spec.kind == "pull" and spec.args == ["--session", "session_x"]


async def test_submit_and_cancel_are_localhost_only(client: TestClient) -> None:
    with patch("streettracker.control.server._is_local", return_value=False):
        assert (await client.post("/api/jobs", json={"kind": "pull"})).status == 403
        assert (await client.post("/api/jobs/anything/cancel")).status == 403


async def test_cancel_unknown_job_404(client: TestClient) -> None:
    assert (await client.post("/api/jobs/nope/cancel")).status == 404


# ----------------------------------------------------------------------
# Playbooks: routes tested with build_playbook patched so nothing real launches.


async def test_status_and_list_include_playbooks(client: TestClient) -> None:
    body = await (await client.get("/api/status")).json()
    assert body["playbooks"] == []
    assert await (await client.get("/api/playbooks")).json() == []
    assert (await client.get("/api/playbooks/nope")).status == 404


async def test_submit_playbook_rejects_unknown_name(client: TestClient) -> None:
    r = await client.post("/api/playbooks", json={"name": "wat"})
    assert r.status == 400


@pytest.mark.parametrize("route", ["/api/jobs", "/api/playbooks"])
async def test_a_request_has_to_be_a_json_object(client: TestClient, route: str) -> None:
    for body, why in [
        (b"kind=pull", "body must be JSON"),
        (b"", "body must be JSON"),
        (b'["enrich"]', "body must be a JSON object"),
    ]:
        r = await client.post(route, data=body)
        assert (r.status, await r.text()) == (400, why)


@pytest.mark.parametrize(
    ("body", "why"),
    [
        ({}, "name must be a string"),
        ({"name": 5}, "name must be a string"),
        ({"name": "wat"}, "unknown playbook: 'wat'"),
        ({"name": "roll"}, "'roll' is destructive — resubmit with confirm=true"),
        ({"name": "roll", "confirm": "yes"}, "'roll' is destructive — resubmit with confirm=true"),
        ({"name": "enrich"}, "enrich requires a valid local session"),
        ({"name": "enrich", "session": "../output"}, "enrich requires a valid local session"),
        (
            {"name": "build-train", "max_per_car": 100_001},
            "max_per_car must be a positive whole number",
        ),
        ({"name": "promote", "confirm": True, "run": 5}, "run must be a string"),
    ],
)
async def test_a_playbook_request_is_refused_with_the_reason(
    client: TestClient, body: dict, why: str
) -> None:
    """The dashboard shows it to the operator."""
    r = await client.post("/api/playbooks", json=body)
    assert (r.status, await r.text()) == (400, why)
    assert client.server.app[server.PLAYBOOKS].list() == []


async def test_a_playbook_knows_the_panels_folders_and_device(
    client: TestClient, env: dict[str, Path]
) -> None:
    with patch(
        "streettracker.control.server.playbooks.build_playbook", return_value=("Promote", [])
    ) as m:
        named = {"name": "promote", "confirm": True, "run": "uk_make_1"}
        assert (await client.post("/api/playbooks", json=named)).status == 200
        assert (await client.post("/api/playbooks", json={**named, "run": ""})).status == 200
    first, second = m.call_args_list
    assert first.kwargs == {"run_name": "uk_make_1"}
    assert second.kwargs == {}  # the panel picks the run itself
    state, ctx = client.server.app[server.STATE], first.args[1]
    assert (ctx.output_root, ctx.runs_dir, ctx.model_path) == (
        env["out"],
        env["runs"],
        env["model"],
    )
    assert (ctx.orin_host, ctx.orin_user, ctx.orin_key, ctx.remote_parent) == (
        state.orin_host,
        state.orin_user,
        state.orin_key,
        state.remote_parent,
    )
    assert ctx.target == str(env["out"])


async def test_submit_enrich_requires_valid_session(client: TestClient) -> None:
    assert (await client.post("/api/playbooks", json={"name": "enrich"})).status == 400
    bad = await client.post("/api/playbooks", json={"name": "enrich", "session": "nope"})
    assert bad.status == 400


async def test_submit_enrich_refuses_a_session_still_recording(
    client: TestClient, env: dict[str, Path]
) -> None:
    (env["out"] / SESSION / f"{SESSION}_data.json").unlink()
    r = await client.post("/api/playbooks", json={"name": "enrich", "session": SESSION})
    assert r.status == 400
    assert f"{SESSION} is not finalised" in await r.text()  # the dashboard shows this
    assert client.server.app[server.PLAYBOOKS].list() == []


async def test_submit_enrich_dispatches_with_session(client: TestClient) -> None:
    with patch(
        "streettracker.control.server.playbooks.build_playbook", return_value=("Enrich", [])
    ) as m:
        r = await client.post("/api/playbooks", json={"name": "enrich", "session": SESSION})
    assert r.status == 200
    assert m.call_args.args[0] == "enrich"
    assert m.call_args.kwargs["session"] == SESSION


async def test_a_second_enrich_of_the_same_session_is_refused(client: TestClient) -> None:
    """Two requests together (a double click: 36 ms apart on 2026-11-28) start
    the playbook once; the other gets a 409 that names the one running."""
    release = asyncio.Event()

    async def hold() -> playbooks.StepResult:
        await release.wait()
        return playbooks.StepResult(True)

    def build(name: str, ctx: object, **kw: object) -> tuple[str, list[playbooks.Step]]:
        return f"Enrich {kw['session']}", [playbooks.Step("hold", action=hold)]

    body = {"name": "enrich", "session": SESSION}
    with patch("streettracker.control.server.playbooks.build_playbook", side_effect=build):
        r1, r2 = await asyncio.gather(
            client.post("/api/playbooks", json=body), client.post("/api/playbooks", json=body)
        )
    assert sorted([r1.status, r2.status]) == [200, 409]
    refused = r2 if r2.status == 409 else r1
    assert f"'Enrich {SESSION}' is already running" in await refused.text()

    runner = client.server.app[server.PLAYBOOKS]
    assert len(runner.list()) == 1
    release.set()
    await runner.wait(runner.list()[0].id)


async def test_submit_build_train_dispatches(client: TestClient) -> None:
    with patch(
        "streettracker.control.server.playbooks.build_playbook", return_value=("Build", [])
    ) as m:
        r = await client.post("/api/playbooks", json={"name": "build-train"})
    assert r.status == 200
    assert m.call_args.args[0] == "build-train"
    assert "max_per_car" not in m.call_args.kwargs


async def test_submit_build_train_passes_the_cap(client: TestClient) -> None:
    with patch(
        "streettracker.control.server.playbooks.build_playbook", return_value=("Build", [])
    ) as m:
        r = await client.post("/api/playbooks", json={"name": "build-train", "max_per_car": 30})
    assert r.status == 200
    assert m.call_args.kwargs["max_per_car"] == 30


@pytest.mark.parametrize("bad", [0, -1, "30", True, 2.5])
async def test_submit_build_train_rejects_a_bad_cap(client: TestClient, bad: object) -> None:
    r = await client.post("/api/playbooks", json={"name": "build-train", "max_per_car": bad})
    assert (r.status, await r.text()) == (400, "max_per_car must be a positive whole number")


async def test_destructive_playbooks_need_confirm(client: TestClient) -> None:
    assert (await client.post("/api/playbooks", json={"name": "roll"})).status == 400
    assert (await client.post("/api/playbooks", json={"name": "promote"})).status == 400


@pytest.mark.parametrize(
    "found",
    [
        {"reachable": False},
        # The newest session's folder stays when the tracker stops.
        {"reachable": True, "service_active": "inactive", "live_session": "session_old"},
        {"reachable": True, "service_active": "active", "live_session": None},
    ],
)
async def test_roll_requires_reachable_recording_device(client: TestClient, found: dict) -> None:
    device = OrinStatus(checked_at=0.0, **found)
    with patch("streettracker.control.server.orin.orin_live_snapshot", return_value=device):
        r = await client.post("/api/playbooks", json={"name": "roll", "confirm": True})
    why = "roll needs the device reachable and actively recording"
    assert (r.status, await r.text()) == (400, why)


async def test_roll_resolves_live_session_and_dispatches(client: TestClient) -> None:
    live = OrinStatus(
        reachable=True, checked_at=0.0, service_active="active", live_session="session_live"
    )
    with (
        patch("streettracker.control.server.orin.orin_live_snapshot", return_value=live),
        patch(
            "streettracker.control.server.playbooks.build_playbook", return_value=("Roll", [])
        ) as m,
    ):
        r = await client.post("/api/playbooks", json={"name": "roll", "confirm": True})
    assert r.status == 200
    assert m.call_args.kwargs["old_session"] == "session_live"


async def test_promote_dispatches_with_confirm(client: TestClient) -> None:
    with patch(
        "streettracker.control.server.playbooks.build_playbook", return_value=("Promote", [])
    ) as m:
        r = await client.post("/api/playbooks", json={"name": "promote", "confirm": True})
    assert r.status == 200
    assert m.call_args.args[0] == "promote"


async def test_submit_reinfer_dispatches(client: TestClient) -> None:
    # reinfer is non-destructive -> no confirm needed.
    with patch(
        "streettracker.control.server.playbooks.build_playbook", return_value=("Reinfer", [])
    ) as m:
        r = await client.post("/api/playbooks", json={"name": "reinfer"})
    assert r.status == 200
    assert m.call_args.args[0] == "reinfer"


async def test_playbook_submit_and_cancel_localhost_only(client: TestClient) -> None:
    with patch("streettracker.control.server._is_local", return_value=False):
        assert (await client.post("/api/playbooks", json={"name": "enrich"})).status == 403
        assert (await client.post("/api/playbooks/x/cancel")).status == 403


async def test_cancel_unknown_playbook_404(client: TestClient) -> None:
    assert (await client.post("/api/playbooks/nope/cancel")).status == 404
