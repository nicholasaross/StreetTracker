# The showcase and the control panel

How the two dev-box web apps work: the showcase (`streettracker showcase`, port 8090) and the
operator control panel (`streettracker control`, port 8095). [`CLAUDE.md`](../CLAUDE.md) keeps
the rules that matter in every session; this is the full reference.

Moved from `CLAUDE.md` on 2026-11-11 with the text unchanged, so the control-panel section
still reads as a build log ("Phase 1 shipped", "Phase 2 in progress"). Both phases are
complete, and the dashboard's recommendation cards name the playbook to run.

**How they start (2026-12-27).** Windows starts both apps at logon, as the scheduled tasks
`StreetTrackerShowcase` and `StreetTrackerControlPanel`. `streettracker autostart` creates the two
tasks, or brings them up to date. To change one, change its definition in `control/autostart.py` and
run the command again. With `--check` it only says what differs.

A task runs `control/run_site.py`. That serves the site without a window and writes what it prints to
`.claude/showcase_detached.log` or `.claude/control_detached.log`, with the log of the run before beside
it (`.previous.log`). Stopping the task ends the site and everything the site started, the panel's
running jobs included. To restart one, in PowerShell:

```powershell
Stop-ScheduledTask StreetTrackerShowcase; Start-ScheduledTask StreetTrackerShowcase
```

**Fast cores (2026-12-25).** Windows 11 runs whatever a service starts on the processor's
efficiency cores. That covers both apps, which Task Scheduler starts, and the panel's jobs.
The same work then takes about twice as long. Every `streettracker` command now tells Windows
not to save power on it as it starts (`common/full_speed.py`). Measured on 60 snaps, with the
commands started by a service as the panel's jobs are:

| | Before | After | By hand |
| --- | --- | --- | --- |
| `alpr-run`, snaps a second | 3.1 | 5.7 | 4.7 |
| `makemodel` (cars already found) | 9.7 | 20.8 | 20.7 |
| `colour` | 11.5 | 24.1 | 24.1 |
| Showcase start-up | 53 s | 30 s | |

Low priority isn't the cause: a process that a service started at normal priority was slowed
just the same. A child process doesn't inherit the setting, so each has to ask for itself.

The first real enrich with it took 59.8 minutes for 8,083 snaps, about 1.8 times faster than a
typical one before
([timings](history/project.md#timings-of-an-enrich-2026-12-25)). The panel's jobs also inherit
Task Scheduler's low *disk* priority, which slows a file read in many small pieces. Later that
day the image commands were changed to read each picture in one go and ahead of the graphics
card, and the three classifiers to share one pass: the same enrich then takes about 25
minutes ([measurements](history/project.md#a-faster-enrich-2026-12-25)). Since 2026-12-27
each snap is searched for vehicles once instead of twice, and it takes about 18
([measurements](history/project.md#one-search-for-the-vehicles-in-each-snap-2026-12-27)).

## Showcase website

`streettracker showcase` serves a local website (`src/streettracker/web/`:
`aggregate.py` + `metadata.py` + `classify.py` + `stats*.py` + `server.py` + `pages.py` + jinja2
`templates/`) that browses the _enriched_ cars across every session in an
output root — plate-read (ANPR) cars joined to DVSA make/model/year/colour —
with the regularly-appearing ones featured, plus a per-car metadata editor
("this is my car", "this is Shaun's car"), and a traffic-statistics page.

```bash
uv run streettracker showcase --output-root output   # http://127.0.0.1:8090/
```

- **Identified cars only.** `web/aggregate.build_showcase` pools each
  session's plated cars into one card per physical car, keyed by canonical
  plate and merged across sessions with the same fuzzy clustering `vehicles`
  uses within one. It works them out **live**, with the two halves of
  `analysis.vehicles.build_vehicles`: the on-disk `*_vehicles.json` can be
  stale, e.g. written before `dvsa-label`.
  It also surfaces the richer DVSA fields (`primary_colour`/`fuel_type`/
  `engine_size_cc`) read straight from `<session>_dvsa_labels.json`.
  "Regulars" = the `different-day` kind (seen on ≥2 calendar dates).
- **User metadata** (name / owner / notes / favourite) persists atomically to
  `<output-root>/showcase_metadata.json`, keyed by plate so a tag follows a
  car across every session. This is the _only_ state the site writes;
  everything else is read-only upstream data.
- **Local-only by default** (binds `127.0.0.1`; the page shows plate data +
  personal tags). `--host 0.0.0.0` opts into LAN exposure. Images are served
  from the output root through a `.jpg`-only, single-segment-validated route.
- **The gallery draws its cards as it is scrolled** (2026-12-26). The page
  carries every car as a row of values, and its script makes 100 cards, then
  100 more whenever the last one comes within 1,200 pixels of view. The rail of
  regulars does the same sideways. Search, filters and favourites work
  on the rows, so they cover every car, drawn or not. The browser's own Find
  (Ctrl+F) sees only the cards drawn so far. Reload and Back return to the same
  place, because the page remembers how many cards it had. Every picture has the
  same 4:3 box, and a photo of another shape is cropped to fill it.
- **`POST /api/refresh` reads only what changed** (2026-12-26). It takes about
  2 s with nothing new and 3 s with a new week-long session, against about 20 s
  before. The first build after a start still reads every session (about 30 s),
  and so does a refresh after something changed them all, such as a reinfer or
  a new plate gate. For the gallery, two things are kept per session
  (`aggregate._session_cars`):

  | What is kept | Until |
  | --- | --- |
  | what was read from the session's folder | one of its files (`_session_files`), the list of its pictures or the plate gate changes |
  | its cars, grouped by plate | the first changes, or another session starts or stops supporting one of its plates |

  The list of pictures is judged by the folder's own date, and only once the
  folder has been still for a minute: files added at the same moment can leave
  the same date. A session that changed in the last minute is read again each
  time. `/stats` has its own memo, described below.
- **"New on disk" badge.** Every page, and a 45 s poll from each open tab, asks
  whether a session was added or changed since the last refresh
  (`_State.stale_sessions`). The answer comes from the state of the JSON files a
  session can have, by name (`SessionFiles.json_files`); it is worked out in a
  worker thread and shared for 5 s, so the badge can lag by that much. Until
  2026-12-25 it listed every session folder, pictures included, which held up
  each page, and every other request, for 1.3-2.6 s. It now takes about 0.1 s.
- **Statistics page** (`/stats`, `web/stats.build_stats`) — each session's
  contribution is computed once and kept until one of that session's files
  changes (`web/stats_tally.py`, `common/filememo.py`), so a refresh re-reads only
  the sessions that changed; the first build after a start reads them all. The
  speeds are worked out in `web/stats_speeds.py`, and the arrival waves of
  `/schedule` in `web/stats_patterns.py`.
  Traffic analytics
  over **all** vehicle tracks (`class_name=="car"`, not just the plated subset;
  bucketed by camera-local `time_start`, so a multi-date session splits
  correctly): daily L→R/R→L journeys (click a day → its 15-min profile),
  day-of-week histogram, weekday×hour heatmap, speed distribution + fastest
  cars (pictured by the tracker's HQ crop of the car, then the tile, then a
  4K snap: a fast car has often left the frame before its 4K snap lands),
  and make/colour mix. A **People** section aggregates person tracks
  (footfall, dwell, heatmap) and — where sessions carry `_people.json` —
  rolls up walker/jogger/cyclist/dog-walk counts (cyclists classified since
  2026-06-13, dog walks since 2026-07-07; earlier jogger counts include
  unfiltered riders, ~+4pp). Charts are dependency-free SVG/CSS. One car track
  ≈ one pass (BotSORT can split). **Speed**: `speed_px_s` is inference-frame
  pixels, shown as px/s unless a calibration is set, then mph. Calibrate via
  `configs/showcase.json` (`{"m_per_px": X}` or `{"road_length_m": D}` →
  `m_per_px = D/801`, the traced road's travel-axis pixel length) or the
  `--m-per-px` / `--road-length-m` flags; see `configs/showcase.example.json`.
  `people` reads the same setting (`analysis/calibration.py`).
  mph is approximate (single global factor, ignores perspective).

## Operator control panel

`streettracker control` serves a standalone web app (`src/streettracker/control/`:
`server.py` + `orin.py` + `introspect.py` + jinja2 `templates/`; the package's
docstring lists every module) on the dev box
that lets the **operator drive the day-to-day procedures without Claude attached
— zero tokens once running**. It is a sibling to the showcase site (separate
port, separate concern), built on the same aiohttp + jinja2 + dependency-free
SVG stack. Both sites render pages, load the makers' logos and send pictures
through `web/pages.py` (since 2026-12-26). Each keeps its own rule for which
session folders may be asked for.

```bash
uv run streettracker control --output-root output   # http://localhost:8095/
pwsh -NoProfile -File scripts/control_panel.ps1      # the same in a window of its own, and opens the browser
```

- **Hosting.** The scheduled task starts it at logon (see the top of this page). The two
  commands above are for a PC without that task: only one panel can have the port.
- **Access split.** Binds `0.0.0.0` so dashboards are LAN-viewable (phone / wall
  screen), but every control action is **localhost-only**, enforced server-side
  (`server._require_local`) — a LAN viewer can watch but can't restart the camera
  service or promote a model. `--host 127.0.0.1` to keep it fully local.
- Background pollers refresh the Orin (~45 s, non-fatal/timeout-bounded) and
  rescan local `output/`+`runs/` (~30 s); model metadata is read sidecar-first
  (`makemodel_b0.meta.json`, written at promotion) then a one-off torch fallback.
  Introspection reads are mtime-cached so a closed session is parsed once.
- **The Orin card shows how the device is doing** (2026-12-25): temperature, fan,
  power, memory, disk and the time since it last started
  (`orin.DeviceReadings`, in `/api/orin` as `readings`). They come with the
  poller's one SSH call. The temperature is the hottest point of the chip and
  turns amber from 89 °C, 10 below the point where the Orin slows itself down
  (it switches off at 104 °C); about 55 °C is normal. A sensor that gives
  nothing shows a dash and leaves the others alone.
- **A slow tracker shows in two places** (2026-12-25). The Orin card warns while
  the device's clocks are not locked, which is how a reboot leaves them, and
  names the command that locks them. A row in the session table says "missed
  N % of frames" when the tracker had no time for 3 % or more of the frames the
  camera sent (`local_sessions.SLOW_MISSED_SHARE`), and for more than 100 of
  them (`START_COSTS_FRAMES`): a start alone costs 30 to 60, which is over 3 % of
  a session of a minute or two. Sessions recorded before the runtime counted
  those frames show nothing, slow or not.

**Phase 1 — decision radiator (shipped, read-only).** Orin live-session status
(service state, live session, runtime, images banked, on-demand pull size/ETA via
`remote_inventory`), local session inventory + enrichment badges (ALPR / DVSA /
vehicles / make-model), corpus stats (`runs/uk_crops_*/manifest.json`),
production-model metadata, training-run make@1 charts, and **retrain / promote
recommendations with the evidence numbers** (`recommend.retrain_recommendation`
/ `promote_recommendation`; defaults: retrain if +15 % cars / +3 makes / +5k
crops vs the model's recorded training corpus, promote if a run beats production
make@1 by ≥0.5 pp). Reuses `cli.pull` SSH/inventory helpers (made non-fatal +
timeout-bounded in `control/orin.py`), `common.output`, and
`analysis.snap_assets`. Tests: `tests/test_control/`.

**Phase 2 — in progress (process control).** Shipped + tested:

- `control/progress.py` — pure per-command **stdout progress parsers**
  (`alpr`/`classify`/`makemodel` `N/total`; `makemodel-train-uk` per-epoch loss/make@1 rows
  for the live curve; pull/dvsa/build counts + summaries) + `estimate_eta`. No
  clock/IO, fully unit-tested.
- `control/jobs.py` — a **subprocess job runner**: streams stdout into the
  parser + a 500-line ring buffer, classifies the exit, holds an in-process
  `SetThreadExecutionState` **wake-lock** while busy, and cancels via Windows
  `taskkill /T`. **Per-lane execution**: a serial **GPU lane** (alpr / classify /
  makemodel / build / train / export-engine) + a serial **net lane** (pull / dvsa /
  vehicles) run concurrently, so a pull overlaps a train but two GPU jobs never
  do (`JobSpec.lane` overrides). In-memory (no on-disk history yet).
- `control/prompts.py` — **`build_prompt`** turns a finished job into a
  complete, self-contained Claude Code prompt (project, command, cwd, exit code,
  captured output tail, command-specific pointer); `summarize_issue` decides
  _whether_ to surface one (non-zero exit, or a traceback / OOM / config-error /
  … marker even on a clean exit).
- server `/api/jobs` (GET list, POST submit [localhost + kind-allowlisted],
  GET `{id}`, POST `{id}/cancel` [localhost]) + a **Processes** dashboard panel:
  a localhost run-bar, live job cards with progress bars/ETA, a **live training
  chart** (loss + make@1 per epoch + pre-training facts, rendered from the parsed
  `epochs` metrics for `makemodel-train-uk` jobs), and — when a job fails or
  looks off — a **"Copy Claude prompt"** button so the operator gets a
  paste-ready help request with zero hand-writing. The localhost guard +
  `POST /api/refresh` from Phase 1 pre-staged this access model.
- **Pull byte-ETA.** The runner forces unbuffered child stdout
  (`PYTHONUNBUFFERED`) so lines stream live, and a per-job **dir-watcher**
  samples the local session dir as it fills toward the remote byte total — a
  real transfer progress bar + ETA, not a spinner. `pull` prints a
  machine-readable `size_bytes` (the main snaps + vehicle HQ crops under
  `--only-main`, via `RemoteInventory.main_bytes` + `vehicle_hq_bytes`, so the
  denominator matches what's copied);
  `PullParser` turns the session/target/size_bytes lines into a generic
  `watch` directive the runner consumes.
- `control/playbooks.py` — a **multi-step playbook engine** (`PlaybookRunner`):
  ordered steps run sequentially, stopping on the first failure (rest →
  _skipped_); each step is a **job** (run on the shared `JobRunner`, so it
  inherits lanes + live progress + the copy-prompt) or an in-process **action**
  (for SSH/file steps). Playbooks (`PLAYBOOKS` registry; `build_playbook(name,
ctx, …)` dispatches, `PlaybookContext` carries paths + device config):
  - **enrich** (`alpr-run` → `dvsa-label` → `dvsa-apply` → `vehicles` →
    `classify` → `people`; until 2026-12-25 `makemodel`, `bodytype` and
    `colour` were three steps in place of `classify`) and **build-train**
    (`makemodel-build-uk` → `makemodel-train-uk` → `makemodel-compare`,
    dated dirs; the last step writes the head-to-head `compare.json` the
    promote recommendation needs) — pure job-chains. build-train takes an
    optional per-car crop cap (`max_per_car`, the dashboard's "max
    crops/car" field → `makemodel-build-uk --max-per-car`, recorded in the
    corpus manifest); a capped run writes `uk_crops_MMDD_576_capN` /
    `uk_make_MMDD_b6_capN`, so it never overwrites the same day's uncapped
    build.
    **enrich refuses a session with no `_data.json`** (400, and the session
    picker lists it as "not finalised" without offering it): a pull of the
    session the Orin is still recording has every file but that one. On
    2026-12-11 one was enriched: `alpr-run` spent 86 minutes with no car
    positions or directions (598 reads rejected as parked plates and none by
    the plate-colour check, against 5,013 and 1,427 in the session before),
    then `vehicles` failed on the missing file. `alpr-run` and `vehicles`
    refuse it too, `pull` says when the session is still recording, and
    rescore, relabel and platecheck leave it out so it can't stop them.
    **A session that photographed no vehicle** goes through every playbook and
    gets empty results (2026-12-27; before that its enrich failed at the first
    step, and so would a reinfer have done, before all the older sessions).
  - **roll** (action: `orin.restart_service` finalises the live session + starts
    a new one, verifies the handover + counts finalised tracks → then a `pull`
    job of the closed session) and **promote** (action: back up `makemodel_b0.pt`
    → copy the best run's `best.pt` in → write the metadata sidecar + corpus
    fingerprint → then a `model-release` job publishes the model as the
    **public** GitHub Release `makemodel-<run>`, its only off-box copy since it
    is too big to commit; since 2026-10-26) — **destructive**, so the submit route refuses them without
    `confirm=true` and the UI shows a confirm dialog. `roll` resolves the live
    session over SSH at submit and refuses if the device is down/idle.
  - **reinfer** (one `makemodel` job per local session → an action that POSTs
    the showcase's `/api/refresh`) — re-runs the classifier everywhere + updates
    the showcase.
  - **guard** (`makemodel` → `bodytype` → `colour`, each with `--only-changed`, on
    every session whose `_by_track.json` files lack the current
    `stationary_guard` stamp → showcase refresh) — applies the 2026-11-14
    stationary-vehicle guard to sessions inferred before it, classifying only the
    snaps whose crop the guard changes. A session drops out once all three of its
    files carry the stamp, so a stopped run resumes where it stopped; with nothing
    left to patch the submit is refused. Since 2026-11-15.
  - **rescore** (`alpr-rescore` → `dvsa-label` → `dvsa-apply` → `vehicles` on
    every session whose ALPR stamp lacks `"ocr_conf": "min_char"` → showcase
    refresh) — applies the 2026-09-28 OCR-confidence fix to already-enriched
    sessions. The sessions table badges them **Plates v2** (amber) until done,
    **Plates v3** after.
  - **platecheck** (`alpr-colour` on every session with ALPR output first --
    the combined gate counts plate support across all rollups -- then
    `dvsa-label` → `dvsa-apply` → `vehicles` per session → showcase refresh)
    -- applies the 2026-10-04 plate-colour check and the current plate gate.
    Sessions badge **Plates v3** (amber) until colour-checked, **Plates v4**
    (green) after. `alpr-colour` shares the GPU lane so it never overlaps an
    `alpr-run` writing the same `_alpr.json`. Plates newly passing the gate
    cost DVSA lookups.
  - `/api/playbooks` routes (localhost submit/cancel; name + session validated,
    destructive-confirm gated; a repeat of a queued or running playbook is
    refused with a 409 naming it, where a repeat is the same name and, for
    enrich, the same session. `PlaybookRunner.submit` checks and registers
    with no `await` between, so two requests together can't both pass; the
    Run button is also disabled while its request is in flight. Added
    2026-12-01: on 2026-11-28 two enrich requests 36 ms apart ran the whole
    playbook twice on one session) + a **Playbooks** dashboard panel: step list with
    live status, the running/failed step's job **inlined** (progress bar /
    training chart / copy-prompt), and Cancel. (Fixed a cancel race: a cancel
    landing during a job's spawn window now reaps the process once it exists.)
- `control/history.py` — **on-disk job/playbook history**: each finished item's
  terminal snapshot (incl. the failed-job copy-prompt) is appended to a capped,
  atomically-written JSON list under the output root (`control_jobs.json`,
  `control_playbooks.json`), and the runners' `snapshots()` merge prior-run
  history with live items — so the panel's recent activity (and prompts) survive
  a restart.
- **`/training` full-page view** (`templates/training.html`) — picks the current
  `makemodel-train-uk` job and shows pre-training facts (backbone / input /
  makes / train+val crops), a large live **loss + make@1 curve** with the
  production make@1 as a dashed reference line, a per-epoch table, the training
  corpus's per-make distribution (brand logos), and — once finished — a
  candidate-vs-production verdict + a one-click **Promote** (localhost,
  confirm-gated, run derived from the checkpoint path). Top-bar nav switches
  Dashboard ↔ Training. The shared brand-mark + `trainChart` helpers live in
  `base.html` so both pages use them.

**Phase 2/3 — complete** for the planned scope. The panel covers the full
operator loop tokenlessly: radiator → run individual processes or one-click
playbooks (enrich / build-train / roll / promote / reinfer) with live
progress + ETAs + a copy-paste help prompt on failure, plus a dedicated live
training page. Possible future polish (not required): per-session enrich/pull
shortcut buttons on the sessions table, and surfacing `control_*.json` in
`.gitignore`.
