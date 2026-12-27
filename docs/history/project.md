# Project history: checkpoints, deploys, people side, migration

> Moved from `CLAUDE.md` on 2026-11-11. The text is unchanged apart from link targets and
> heading levels. It is a dated record, written as the work happened: later entries correct
> earlier ones, and passages marked SUPERSEDED, CORRECTION or UPDATE say where. "Above" and
> "below" refer to the old file's layout. For what is true now, read "Current state" in
> [`CLAUDE.md`](../../CLAUDE.md).

## ⮕ Start here — 2026-06-13 checkpoint

Everything from the last sprint is **merged (#57–#64) and on `main`** (clean
tree). The detailed history lives in the sections below; this block is the
"resume from cold" summary.

The handoff that followed this paragraph in the old file is in
[plate_gate.md](plate_gate.md).

### Live on the Orin (as recorded 2026-11-10)

**Live on the Orin** (#63 runtime bundle deployed 2026-06-13; code updated to
`5f4ceb4` on 2026-10-04 for E1.5(c), see step 6.2 above; `6707789` on
2026-10-26 for the startup wait for the boot's first NTP sync (PR #136) and
`YOLO_AUTOINSTALL=false` (#137); **now `0b817b7`**, pulled on 2026-11-10 and
started by a panel roll at 17:18 GMT; service active, NRestarts=0). Its one
behaviour change over `6707789` is the summary-page stall fix (PR #145, see
[Device runtime notes](../../CLAUDE.md#device-runtime-notes-orin-nano-8gb-super)); it also
carries the shared file helpers (#144, imports only on the device) and
formatting / type annotations (#143). `session_20261110_171836` is the first
session recorded with the fix. Rollback: `git checkout 6707789` + restart.
Still live from earlier deploys:

- **per-direction pipeline bands** `pipeline_t_usable_by_direction =
{forward(R→L):[0.10,0.20], reverse(L→R):[0.30,0.60]}` (reverse lower edge
  nudged 0.25→0.30 on 2026-06-19, **validated 2026-06-22** on the ~72h
  `session_20260619_111111` soak — L→R per-car 73-82 % → **92.3 %**, net
  per-car ~48 % → **57.9 %**). **SUSTAINED-RATE CORRECTION (2026-07-09):
  that 57.9 % was ONE favorable soak — three later completion-bbox
  sessions (0628/0703/0707) cluster at net **~40-45 %** (L→R ~73-80 %,
  R→L ~9-11 %), and 0628 predates the 07-07 dog-class deploy so it's
  session variance, not snap-contention. The reverse-band conclusion is
  unchanged (L→R = win, R→L HW-only); only the headline number was
  over-anchored on one good soak — quote ~40-45 % net, not 57.9 %.**
  **Post-deploy verdict
  (2026-06-19, two ~70h soaks) falsified the R→L half** of the 2026-06-11
  re-analysis: L→R is the win (per-car ~73-82 %), R→L is camera-geometry-capped
  at ~15-20 % at _every_ position (the "R→L reads far" finding was a
  motion-window-hint artifact that completion-time bboxes corrected; honest net
  per-car ~48 %, not the inflated 63.9 %). R→L now needs hardware, not tuning.
  Detail in the [snap-gate config layout](../../CLAUDE.md#snap-gate-config-layout) section.
  **⮕ SUPERSEDED 2026-07-28 — R→L SOLVED IN SOFTWARE (read this before
  quoting anything above):** every "R→L camera-geometry-capped / HW-only /
  needs hardware" claim in this bullet is **falsified**. The cap was
  contaminated crops (recorded done-bboxes sit a median ~510 4K px off the
  car + ~34-53 % of R→L "reads" were static parked/background plates), NOT
  geometry. The full-frame trajectory-matched crop path (`alpr-run
--crop-mode fullframe`, the default since 2026-07-28, PR #94/#95)
  recovered R→L to **per-car parity in software** — production **R→L 69.7 %
  / L→R 66.8 %, net 68.3 %** (was ~9-17 % R→L / ~45 % net). No 2nd camera.
  The remaining variance is now time-of-day (day ~74.7 % vs dusk/dark
  ~45.4 %) → the residual capture lever is **night capture, characterised
  2026-08-12 as MOTION BLUR, not underexposure** (night plates are still
  detected but glyph-smeared → fix is a faster night shutter + IR fill, NOT
  brightening). Not geometry. See Next-steps item 5.
- **`vehicle_classes = [0,1,2,3,5,7]`** (person+car+bike+moto+bus+truck; was
  `[0,2]`).
- **completion-time bbox capture** (`TrackRecord.main_snap_bboxes_done`) —
  sessions recorded _after_ the deploy carry the bbox at snap-landing time, and
  `alpr-run` prefers it (exact crops, no extrapolation).
- rollback: on-device `configs/camera.json.bak.20260613T075913Z`, git `523c820`.

**State:** `session_20260608_125639` pulled (56 GB) + enriched (alpr + dvsa =
1,174 new labels, 59 parked beacons suppressed). Showcase live on **:8090**
(~2,700 cars).

### People side

**People side (shipped 2026-07-07):** `streettracker people` writes
`{session}_people.json` — walker/jogger/cyclist kinds (jogger ≥2.5 m/s,
the empirical valley; cyclist via bicycle-track pairing so riders don't
pollute joggers) + `dog_walker` via temporal+direction pairing (PR #70).
Panel-integrated: allowed job kind (net lane), 6th enrich-playbook step,
sessions-table badge (PR #71). All 23 local sessions backfilled (~28k
classified: 76 % walkers / 23 % joggers / 1 % cyclists; pre-06-13 jogger
counts include unfiltered riders, ~+4pp — no bicycle class then).
**Dog class 16 live on the Orin** since 2026-07-07 08:11
(`vehicle_classes=[0,1,2,3,5,7,16]`, rollback
`camera.json.bak.20260707T065646Z`); 3 dog tracks in the first 5 h, so
YOLOv8m sees dogs here. Coverage soak (`.claude/person_coverage.py`,
5 soaks / 13,359 person tracks): 66.7 % of person tracks get a 4K snap
(cars 94.4 %) — gap is short-dwell/BotSORT-splits, NOT band geometry;
no person-specific snap gate needed. Both ancestor repos archived
2026-07-07 (migration closed).

### The 2026-07-07 next-steps list

**Next steps (updated 2026-07-07), priority order** (older list; the
2026-09-28 handoff above takes priority):

1. **Merge PR #72** (stats-page people kinds; CI green, awaiting operator
   merge) → restart the showcase on :8090 to pick it up.
2. **Dog-walk first light — tokenless operator loop.** Let the live
   session soak a few days → panel **roll** → **enrich** (now writes
   `_people.json`) → first real `dog_walkers` count on `/stats`.
3. **Person-count hardening:** (a) class-flip guardrail — cross-check
   `class_name` against `speed_px_s` + bbox aspect ratio at finalize
   (kills the parked-car-labelled-person corruption, hardens footfall);
   (b) same-session walk dedup — BotSORT splits inflate walk counts;
   within-session appearance matching only (reuse `vote_color` infra),
   deliberately NO cross-session person re-id (privacy line).
4. Make classifier (B6, the VLM bake-off, body type): moved to
   [makemodel.md](makemodel.md#b6-the-vlm-bake-off-and-body-type-2026-07-08-to-2026-09-25).
5. R→L solved in software, and night capture: moved to
   [anpr_tuning.md](anpr_tuning.md#rl-solved-in-software-night-capture-2026-07-28-to-2026-10-05).
6. **JP7:** wheel gate re-checked 2026-07-07 — still no jp7 index.
   Re-run `scripts/check_jp7_wheel.ps1` before any flash; stay on JP6.
7. **Parked by choice — people P0 (retention policy).** Deliberately
   deprioritised (operator call, 2026-07-07). Person 4K imagery
   accumulates indefinitely on the dev box (Orin prunes at 7 d, dev box
   never); records-forever/sweep-images-after-N-days is the sketched
   design. Revisit when ready — it stays last until the operator says
   otherwise.

**Ops (learned the hard way):** launch long jobs **detached (WMI/VBS, outside
the Claude helper tree)** AND **verify completion by artifact mtimes, never a
log tail** — a reaped batch's frozen log is indistinguishable from a working
one (cost ~2 days, 2026-06-11→13). **The dev box idle-sleeps** (~Kernel-Power
42; killed the 06-13 overnight build) — unattended long jobs need a
`SetThreadExecutionState` wake-lock (pattern in `.claude/rebuild_0614.ps1`) or
run them daytime while active. Showcase restart: `uv run streettracker
showcase --output-root output --port 8090` (detached). Orin prunes 4K snaps
after **7 days** — pull within the week. `pull --skip-existing` is resumable +
large-session-safe since #64.

## Migration status

Clean-slate replacement for VehicleTracker + NanoTracker. **Migration
complete** — both ancestor repos archived on GitHub 2026-07-07.

| Phase | Scope                                                                   | Status                                                                                                                 |
| ----- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| 0     | repo init + pyproject + CI + configs                                    | done                                                                                                                   |
| 1     | `common/`: schema, color, output, hourly, summary                       | done                                                                                                                   |
| 2     | `inference/` (Ultralytics) + `sources/` (RTSP, file)                    | done                                                                                                                   |
| 3     | `device/`: live runtime, snapshotter, dashboard, IR                     | done — PRs #7/#8/#10/#11/#12/#13                                                                                       |
| 4a    | `analysis/`: recolor + debug-color                                      | done                                                                                                                   |
| 4b    | `analysis/alpr/` wholesale port                                         | done                                                                                                                   |
| 5     | CLI: `pull`, `export-engine`, `setup_orin.sh`, systemd                  | done                                                                                                                   |
| 6     | (opt) Nano archive role                                                 | not started                                                                                                            |
| 7     | cutover: enable systemd on Orin + decommission Nano + archive old repos | **done** — Orin live since 2026-05-22; `VehicleTracker` + `NanoTracker` archived 2026-07-07 with superseded-by banners |

## Cutover status

Phase 7 cutover happened **2026-05-22**. Orin `streettracker.service`
active since 15:42 BST; old Jetson Nano `nano_tracker.py` SIGTERM'd
cleanly after 986,619 frames over 27.6h. **Repo archival DONE
2026-07-07** — both repos archived with a "Superseded by StreetTracker
as of 2026-07-07; read-only" banner prepended to each CLAUDE.md.

Two config-mismatch bugs surfaced + hardened in PR #15:

1. **Stream-name lookup is forgiving.** `cli/run.py` falls back to
   matching `stream.quality` when `nano.preferred_stream` doesn't match
   any `stream.name`. Matters for configs migrated from NanoTracker.
2. **`engine_path` validated at config load.** Missing engine file
   surfaces as `ConfigError: $.inference.engine_path: file ... does not
exist (resolved to <abs>)` at startup instead of a 5s-later
   Ultralytics traceback.

A fresh deploy where you scp the live `configs/camera.json` back into
place Just Works without manual edits even if engine target or stream
names differ from the example.

## Summary-page stall (found and fixed 2026-11-10)

From the old "Device runtime notes" list.

- **Summary-page stall: found, fixed and deployed 2026-11-10 (live from
  `session_20261110_171836`; confirmed on that session 2026-11-13).**
  The runtime rebuilt the summary page inline in `process_frame`, 11.76 s
  after each kept track ended (10 s idle + the 16 frames a track takes to
  expire), converting every record the session held. On the Orin that took
  **0.5 s + 0.24 ms per record** (0.75 s at 1,000 records, 2.4 s at 8,000),
  and no frame was processed meanwhile. Measured on the seven sessions with
  trajectory logs (`.claude/loop_stall_check.py`, 46,376 tracks): **5.5 % of
  kept tracks end at a rebuild**, about 2.2 % are one pass recorded as two
  tracks, and 4K snaps in flight at a rebuild get a late completion time. So
  some "BotSORT splits" were self-inflicted, and data late in a long session
  is worse than early. The fix keeps the page's rows ready
  (`common.summary.SummaryRows`, one row serialised per kept track at
  finalise) and writes the files from a worker thread
  (`runtime.start_html_write`); the on-loop cost of a rebuild at 8,000 records
  drops from ~1.4 s to ~3 ms on the dev box. Timed on the Orin itself before
  the restart, on the then-live session's 6,838 records: the old page
  generation took 1,254 ms, the new render 4.9 ms (plus a 14 ms file write in
  the worker thread), with identical output. **Still to do:** once
  `session_20261110_171836` has been rolled and pulled, run
  `uv run --no-sync python .claude/loop_stall_check.py output session_20261110_171836`.
  Tracks ending at a rebuild instant should be down to the chance level (a
  pre-fix session shows about 13 times chance, e.g. 479 against 36), with no
  pile of ends at the instant. Sessions recorded before the deploy keep their
  splits.
- **Confirmed 2026-11-13** on `session_20261110_171836`, the first session
  recorded with the fix, with the same script. Tracks ending at a rebuild
  instant: 29 against 21 expected by chance (pre-fix: about 13 times chance),
  an excess of 8 = 0.2 % of kept tracks (was 5.5 %). 29 of 2,309 rebuilds
  coincided with a track end (1.3 %); about one pass was recorded as two
  tracks (0.0 %, was about 2.2 %). No track showed a logged-point gap at a
  rebuild, so the stall-length table is empty. 4K snaps fired in the 0.7 s
  before a rebuild landed in a median 0.54 s (n = 183) against 0.55 s for all
  others (n = 11,579).

## Rest of the Orin runtime work from the 2026-11-10 review (2026-11-13)

Three changes to `device/runtime.py`, the remainder of the review's Tranche 3.
On `main`; not deployed when written (the Orin stayed on `0b817b7`).

**Deployed 2026-11-13.** The Orin went from `0b817b7` to `e894211` (`git
pull`; no dependency or config-schema change, so no `uv sync`), which also
brought the CLI command table the service starts through. Checked on the
device before the restart: the runtime imports, the live `camera.json`
parses and `streettracker run --help` dispatches. A panel roll restarted the
service at 08:02 GMT: the old code closed `session_20261113_065513` (85
tracks) and the new code opened `session_20261113_080245`, with the stream
open, the engine loaded and the snap planner in road-gate mode within ten
seconds, and nothing in the journal beyond the two usual start-up warnings.
The old session's shutdown was still the old code's, so the new drain and
write order are first used when `session_20261113_080245` is rolled.
Rollback: `git checkout 0b817b7` + restart.

Checked again 4.5 h later (12:34 GMT): the service had not restarted, the
session held 597 finalised tracks and 2,144 4K snaps, all three snap passes
had fired (65 trigger crossings, 2,170 pipeline fires, 531 door fires), the
summary page was current, no temp file was left behind, and the journal had
no traceback, failed frame or failed page write.

**First shutdown on the new code, 2026-11-14 08:09 GMT** (a panel roll of
`session_20261113_080245`, 24 h 6 min, 802,235 frames). From SIGTERM to
"session ended" took 0.84 s. The files landed in the designed order: the
summary page and `vehicles.json` at 08:09:06.254, `_hourly.json` at .494,
`_meta.json` at .502 and `_data.json` last at .874. `_events.jsonl` and
`_data.json` both hold 1,276 records (of 8,935 raw tracks), so the drain lost
none; the meta carries no `recovered` block; no temp file was left; and the
journal for the whole session has no traceback, failed frame, failed page
write, slow render or drain warning. The snapshotter dropped 795 of 5,447
submits at the concurrency cap (14.6 %), inside the 10.7-17.7 % range of the
eleven sessions before it, with latency p50 568 ms / p90 802 ms and no failed
snap, which is what unchanged drop behaviour would look like. The service was
restarted 2 s later and opened `session_20261114_080909`.

- **One sharpness measurement per track per frame.** `process_frame` walked
  the active tracks three times (trigger, pipeline, door) and measured the
  Laplacian sharpness of the same box on the same frame in both the trigger
  and the pipeline pass. It now measures each track once
  (`_probe_active_tracks`) and the three passes share the result. The passes
  were kept whole and in their old order on purpose: the snapshotter refuses
  a submit once `max_concurrent` snaps are in flight, so the order of submits
  across tracks decides which fire is dropped, and a track-by-track loop
  would have let one car's pipeline fire take the slot another car's trigger
  crossing needed. Checked by loading the old and new `runtime.py` side by
  side and driving both through 600 randomised scenes with the real
  `SnapPlanner` (road-gate and right-half modes, pipeline on and off, a door
  zone on half of them, a snapshotter that drops at a cap of 1, 2 or 4):
  7,601 fire attempts, 1,899 drops and 2,745 blur skips, with every submit,
  drop, counter and record identical. `process_frame` was split into
  `_update_ir` and `_plan_snaps` and no longer carries `# noqa: C901`.
- **The shutdown drain runs on the event loop.** `_drain_active` used to run
  in a worker thread under `asyncio.wait_for`. A finalise-time rescue fire
  there would have called `asyncio.create_task` off the loop and raised, and
  the exception would have left `run_session`'s `finally` block before
  `write_session_outputs`, so the session would have ended with no
  `_data.json`. It never happened live (the road gate never rescues, and
  `batch` has no snapshotter). A thread that outlived its timeout would also
  have gone on appending records while the outputs were written. The drain
  now runs on the loop, yields between tracks, stops at `shutdown_grace_s`
  (logging how many tracks it did not reach), and logs a track that fails to
  finalise instead of abandoning the rest. `IRDetector.open_period_start_unix`
  replaces the runtime's reach into the detector's private field.
- **End-of-session JSON is atomic, `_data.json` last.** `save_data_json`,
  `save_meta_json` and the hourly rollup go through
  `common.fileio.atomic_write_json`, in the order hourly, meta, data (it was
  data, meta, hourly, each written in place). `pull` decides a session needs
  rebuilding by a missing `_data.json`, so a shutdown killed part-way
  (systemd's stop timeout) is now always rebuilt; before, a kill after
  `_data.json` left a session that looked finalised with no meta or hourly
  file. File contents are byte-for-byte what they were.

## CLI command table (2026-11-13)

From the 2026-11-10 review (Tranche 4). The subcommand list was kept in three
places in `cli/__init__.py`: the module docstring, the `_HELP` string and a
27-branch `if` chain. They had drifted (`colour` was missing from the
docstring). `cli/commands.py` now holds one table, `COMMANDS` (name, one-line
summary, `module:function` target), and the help text and the dispatch are
both built from it. Targets are strings, so a command's module is still
imported only when that command runs.

Checked by parsing the old `_HELP` and `if` chain from `main` with `ast` and
comparing them with the table: 27 commands, with the same names, order,
summaries and targets. The one visible change is that the help columns line
up (the hand-written columns were uneven). `main` dropped its
`# noqa: C901`. The tests check every target against its module's source, so
they run where torch is not installed, and check that the control panel's
job-kind tables only name commands the CLI has.

## Tests for `alpr-run` and the preferred pipeline (2026-11-13)

From the 2026-11-10 review (Tranche 4). The main enrichment path was the
least-tested code in the package: `cli/alpr_run.py` at 39 % line coverage
(its `main()` and `_build_pipelines` never ran in a test) and
`analysis/alpr/preferred.py` at 52 % (only the OCR-output unpacking). They
are now at 99 % and 100 %, with 84 new tests and one small fix (below).

- `tests/test_cli/test_alpr_run.py` runs `main()` on a synthetic session of
  eleven snaps. Everything of ours is real (snap discovery, bbox hints, the
  ghost mask, `PipelineRunner`, the static-plate filter, the plate-colour
  check, the rollup, the files written); only the two models are replaced,
  by a detector that returns the plate box painted into each snap and a
  recogniser that returns that snap's scripted text. The scene holds a car
  whose plate rides with it, a right-to-left car that picks up another
  car's yellow plate, a parked plate, an empty snap and a corrupt one. It
  also feeds what `main()` prints to the control panel's progress parser
  and issue scan, and checks which detector and recogniser
  `_build_pipelines` wires up for each flag combination.
- `tests/test_analysis/test_alpr/test_preferred_models.py` puts stand-ins
  for `onnxruntime`, `open_image_models` and `fast_plate_ocr` in
  `sys.modules`, so the wrapper code runs where the `alpr` extra is not
  installed. Checked by running the CLI and ALPR tests with torch,
  Ultralytics and those libraries made unimportable: 482 passed.

Found while writing them, and fixed: `_direction_by_track` raised
`AttributeError` on a `_data.json` entry that is not an object, where its
`except` (`KeyError`, `TypeError`, `ValueError`) was meant to skip it. It
now skips such an entry. `alpr-run` as a whole still stops on that file:
`snap_assets.load_bbox_index` and `load_done_bbox_index`, which run first
and are shared with the classifier commands, call `.get` on each entry
unguarded. The runtime never writes such a file.

## `/stats` remembers each session (2026-11-13)

From the 2026-11-10 review (Tranche 4). `build_stats` was one 320-line
function that re-read every session's files on every showcase refresh: about
10 s for 59 sessions (125,853 car journeys, 105,642 person tracks), 7 s of it
JSON decoding and 2.7 s the plate-support scan, although a closed session's
files never change.

It is now a per-session tally plus a merge. `_tally_session` computes
everything one session contributes, from that session's files alone;
`_Tally.merge` adds tallies up; `build_stats` folds them in session order and
finishes the page. Each tally is kept (`common/filememo.py`, `FileMemo`)
against the modification time, size and file id of the five files it is
computed from, and recomputed when one of them changes, appears or
disappears. `build_stats` dropped its `# noqa: C901`.

The tallies have to add up to exactly what one pass over every record gives,
and order is part of that: a tie in a chart goes to whichever value was seen
first, a mean depends on the order its floats were summed in, and the
dicts' own order reaches the page. So lists are joined in session order and
dict keys keep first-seen order. A session keeps only its own eight fastest
tracks, which is enough for the overall eight.

Two related costs went with it. `load_plate_support` found the rollup files
by globbing inside every session directory (tens of thousands of snaps
each), over a second per call even when its cache hit; it now builds each
path from the directory name and remembers each file's counts separately,
so one re-enriched session costs one file. A rollup whose name does not
match its directory is no longer counted; none exists (57 found either way).
The fastest-cars board's best reads are remembered per rollup too.

Measured on the dev box, on the real `output/`:

| | Before | After |
| --- | --- | --- |
| First build in a process | 9-11 s | 7-9 s |
| A repeat build, nothing changed | 9-11 s | 0.3-0.5 s |
| A repeat build after six sessions changed (frozen copy) | 9-11 s | 1.1 s |

Checked three ways. The old and new code, run back to back on the live
`output/`, give the same SHA-256 of the stats JSON in px/s and in mph, key
order included. On a frozen copy of every session's JSON (403 files, 508
MB), the new code built once, six sessions were then changed the way real
jobs change them (records dropped, labels halved, a people file removed,
colours re-inferred, a rollup rewritten, a session removed), and the warm
rebuild re-read exactly the five that still existed and matched what the
old code computes from scratch on the changed copy. And a test holds the
adding-up property itself: the same 400 random records give the same page
whether they sit in one session or are cut across four.

The showcase gallery (`build_showcase`) is not memoised and still rebuilds
in full on a refresh (until [2026-12-26](#a-lighter-gallery-and-a-faster-refresh-2026-12-26)).
The running showcase needs a task restart to pick the change up.

## CI check of the `.claude` scripts (2026-11-13)

From the 2026-11-10 review (Tranche 5). The 58 tracked `.claude/*.py`
scripts are the record of how the numbers in these docs were produced, and
28 of them import the package, but nothing linted or exercised them, so a
refactor could rename what they use unnoticed.

They can't be run in CI (they need session data, a GPU or the camera), so
they are checked from source:

- `tests/test_claude_scripts.py` compiles each tracked script and checks
  every name it takes from `streettracker`: 105 imports by name of 58
  distinct names, and attributes reached through a module alias. Package
  modules are read as source too, so it runs without torch or the `alpr`
  extra. Shown to work by renaming `snap_assets.load_bbox_index` and
  `vehicles._colour_group`: eight scripts' tests failed, each naming the
  script, the line and the missing name.
- CI runs `ruff check --select F .claude/` (pyflakes only, not the
  package's style rules). Getting there took 24 fixes across ten scripts,
  all trivial: 21 f-strings with no placeholders and three unused
  `collections` imports.

The four refactors merged earlier the same day (#148 to #151) had broken
none of the scripts. Untracked scripts on the dev box are left alone.

## One CNN inference command (2026-11-13)

From the 2026-11-10 review (Tranche 4). `makemodel`, `bodytype` and `colour`
each carried a copy of the same command: `bodytype_infer.py` and
`colour_infer.py` were the same code with the names swapped, and `infer.py`
shared the classifier set-up, the preprocessing, the argument parser, the
per-snap loop and the file writing. A fix had to be made three times.

`analysis/makemodel/session_infer.py` now holds the common parts:
`SnapClassifier` (checkpoint, crop, preprocessing), `TopOneClassifier` (one
softmax head with named classes), `aggregate_top_one` (the per-track vote)
and `SessionInference` (the command, with the head-specific steps left to a
subclass). The three modules keep their public names (`MakeModelClassifier`,
`BodyTypeClassifier`, `ColourClassifier`, `aggregate_by_track`,
`DEFAULT_MODEL`, `main`) and are down to their classifier and what differs:
96 lines each for body type and colour, from about 280.

Checked on a scratch copy of `session_20261113_065513` (115 vehicle snaps)
with the production models on the GPU. First the method: the old code, run
twice, gave identical files, and they matched the files the panel's enrich
had written in the real session. Then 29 cases were run with the old and
the new code (each command by default, with `--crop-mode hint`, `--cpu`,
`--limit`, a changed pad and input size, a high threshold, `--top-k`, and
the three refusals) and every exit code, printed line and output file
compared: 27 identical. The two that differ are the `--help` text of
`bodytype` and `colour`, which now list `--input-size` after
`--road-polygon` and explain it and `--cpu`, as `makemodel` always did.

31 new tests run each command end to end on a synthetic session with a
random-init checkpoint and pin what it prints and writes; `main()` of
`bodytype` and `colour` had no test before.

Found on the way, not changed: the control panel shows no progress for
these three commands. They print `N/M classified`, and the panel's batch
parser looks for `[batch] N/M done`. The line is now printed in one place
(`SessionInference.main`).

## Panel progress for the classifier commands (2026-11-14)

The gap noted above is closed. `makemodel`, `bodytype` and `colour` print
`N/total classified`; the control panel gave `makemodel` the batch parser,
which wants `[batch] N/total done`, and gave the other two no parser at all,
so all three ran with no progress bar and no ETA. The mismatch dated from the
first inference command: the parser's test fed it a hand-written
`[batch] 50/100 done` line that the command never printed.

`control/progress.py` now has a `ClassifyParser` for the three commands. It
reads the count from the progress line and keeps the command's closing line
as the job's summary. For `bodytype` and `colour` that is the summary they
already had; for `makemodel` it replaces the path of the last file written
with the run's tally (`40 tracks classified, 37 above conf 0.4 ...`).

The commands' output is not changed. A test in the torch job now runs each
command and feeds what it prints to the parser the panel picks for it; run
against the old parser, it fails for all three. The running panel loads the
change at its next restart.

Seen working on 2026-11-14, on the enrich of `session_20261113_080245`
after the panel was restarted: `makemodel` counted `classified 100/2456`
up to 2,456 with an ETA from the first line, and `bodytype` and `colour`
did the same in steps of 200. Each finished job's summary was its closing
tally line.

## A real-output test for every panel progress parser (2026-11-15)

The control panel reads each job's progress from what the command prints
(`control/progress.py`). Until now only `alpr-run` and the three classifier
commands had a test that fed the command's own output to its parser. The
other parsers were tested on hand-written transcripts, which is how the
classifier commands went without a progress bar until 2026-11-14.

Each remaining job kind now has a test, among the command's own tests, that
runs its `main()` and feeds what it prints to the parser `make_parser` picks:

| Job kind | Test module | Replaced by a stand-in |
| --- | --- | --- |
| `pull` | `tests/test_cli/test_pull.py` | the device behind `ssh`, `sftp` and `scp`; run as the panel runs it (`--only-main --skip-existing`) |
| `dvsa-label` | `tests/test_cli/test_dvsa_label.py` | the DVSA client; run under the confidence gate and the combined gate |
| `alpr-rescore` | `tests/test_cli/test_alpr_rescore.py` | the OCR model |
| `alpr-colour` | `tests/test_cli/test_alpr_colour.py` | nothing |
| `makemodel-build-uk` | `tests/test_analysis/test_makemodel/test_uk_dataset.py` | the vehicle detector; plate mode |
| `makemodel-train-uk` | `tests/test_analysis/test_makemodel/test_uk_dataset.py` | nothing: a real run on CPU that stops early |
| `makemodel-compare` | `tests/test_analysis/test_makemodel/test_compare.py` | the vehicle detector |

**One parser was dead.** The header line of `dvsa-label` was reworded on
2026-10-04 with the combined plate gate (`4d0d7f6`): "N distinct high-conf
plates" became "N distinct plates passing the gate". The panel's pattern
kept the old wording, so for six weeks the job showed no total and no
"looking up" phase. The pattern is fixed. The parser's docstring also said
the runner watches the labels file grow. No such watcher exists and the
command prints nothing per lookup, so the job shows a total but no moving
bar; that is as it was before 2026-10-04 and is not changed here.

The other six parsers match what their commands print.

**Check that the tests hold.** Each of the 20 patterns in
`control/progress.py` was replaced in turn by one that matches nothing, and
the real-output tests run. 18 of the 20 failed a test. The two that did not
were the `alpr-run` "running pipeline" phase, which the next count line
overwrites, and the trainer's early-stop line, which a run that completes
never prints. The `alpr-run` test now follows the phase line by line and the
training test stops early (patience 1), and all 20 fail a test.

The running panel loads the `dvsa-label` fix at its next restart.

## A lookup count for `dvsa-label` (2026-11-15)

`dvsa-label` printed nothing between its header and its closing tally, so
the panel could show a total for the job but no moving bar and no ETA, on
the one enrichment step that waits on the network.

The command now prints `[dvsa-label] N/total looked up` before the first
lookup, every 25 lookups and after the last. The count is of the lookups the
run makes, not of the plates that passed the gate: a plate already in the
labels file costs no lookup and is not counted, so a re-run after a gate
change shows a bar over the handful of new plates. A lookup that fails is
counted, so the bar reaches the end. A run with nothing to look up prints no
count line and its bar is filled by the closing tally, as before.

`DvsaLabelParser` reads the count (`_DVSA_LOOKUP_RE`). The header still sets
the "looking up" phase and the number of plates until the first count line
arrives.

Tests run the command on a 30-plate session with the DVSA client replaced:
a first harvest (one lookup failing, three plates not on the register), a
second run that looks up only the failed plate, a run with nothing to look
up, and `--limit`. Replacing any of the three `dvsa-label` patterns with one
that matches nothing fails a test. Not run against the live DVSA API: a real
run spends lookups and rewrites a session's labels file.

The running panel reads the count after its next restart; until then the
new lines only appear in the job's log.

## The Orin's clocks were never locked again (found 2026-12-25)

From the December 2026 code review. `setup_orin.sh` runs `jetson_clocks` once,
at set-up. That lock ends at a reboot, and nothing locked the clocks again after
the reboot of 2026-06-28 07:35 (the Orin's own log has boots on 21 May, 28 June
and 23 October). Nothing failed either, so it went unnoticed for six months.

| Sessions | Time per frame | Frames per second | Detections a second, car in view |
| --- | --- | --- | --- |
| 21 before the reboot (to `session_20260622_190439`) | 55-67 ms, median 62 | 9.85-9.93, median 9.92 | median 10.01 (24,503 cars) |
| 46 since (from `session_20260628_073521`) | 82-112 ms, median 94 | 8.77-9.89, median 9.16 | median 8.67 (125,282 cars) |

(The first two figures are from every `_meta.json`. `avg_infer_ms` there is a
running average over about the last second of a session, so one value is noisy;
the two groups still don't overlap. The 9.89 is a session that spent 15 of its
17 hours in IR mode, where nothing is inferred.) The camera sends 10 frames a
second, so a tracker that needs 94 ms on average has no slack: whenever a frame
takes longer than 100 ms the next ones queue, and the queue drops its oldest
beyond two.

The last column is the sharpest test of the tracker's speed, and it works on any
session: `num_detections / duration_visible` of the car tracks seen for 2 s or
more. A tracker that keeps up detects a car in all 10 frames of a second. Of the
sessions with 50 such cars or more, every one before the reboot has a median of
10.00-10.03 and every one since of 8.50-8.89. So with a car in view the tracker
missed 13 % of the frames, more than the all-day average suggests. Only 0.6 % of
the cars since reach 9.5, so a few cars settle whether it keeps up.

Snaps therefore fire later. Comparing the sessions of 19 and 22 June with those
of 7 to 30 July, which ran the same bands, the plate sat 137 px (L→R) and 225 px
(R→L) further along in a track's first snap, and daytime reads (10-16 h) fell
from 84.7 to 75.8 % of cars L→R and from 86.2 to 84.1 % R→L. It is not a clean
comparison: the camera's own reply time also rose by about 50 ms.

A read-only check on 2026-12-25 found the device in its 15 W mode (mode 0, the
lowest of three) with the GPU free to run between 306 and 612 MHz.

What changed:

- `scripts/systemd/streettracker-clocks.service` runs `jetson_clocks` at every
  boot, after `nvpmodel.service` has set the power mode. It is a unit of its own
  because it has to run as root, and `streettracker.service` starts with a
  `PATH` whose first folder its own user can write to.
  `setup_orin.sh --clocks-only` installs it and locks the clocks at once.
- The runtime counts the frames it drops and records them, with the clock
  limits, in `_meta.json`. It warns in the journal when a session starts with
  free clocks.
- The control panel warns on the Orin card while the clocks are free, and marks
  a session that missed 3 % or more of the camera's frames.

**The proof (2026-12-25).** The clocks were locked by hand at 15:31:43 GMT with
`sudo jetson_clocks`, in the middle of `session_20261221_162917` and with nothing
else changed. The tracker kept running.

| The same session | Before the lock | After it (15:33 to 16:00) |
| --- | --- | --- |
| Time per frame, from the page | 108 ms (at 15:11) | 58.5-61.8 ms (12 readings) |
| Frames a second | 9.07 (since the session's start) | 9.90 |
| Detections a second, people in view for 5 s or more that day | median 8.53 (141 people) | median 9.82 (24 people) |

(No car passed in that half hour, so people stand in for them.) The hottest
sensor read 55 °C after 35 minutes, against 54 °C before.

**Live on the new code (2026-12-25).** A panel roll at 16:28 GMT closed
`session_20261221_162917` and started `session_20261225_162805` on `6d944e9`.
The shutdown took 4 s, all 4,147 kept tracks are in `_data.json`, and the first
frame of the new session came 16 s after the last of the old one. The pull
brought all 14,485 4K pictures and 14,173 vehicle crops, checked against the
Orin by name and size, with none damaged.

The hour between the lock and the roll confirms the table above on more people:
in view for 5 s or more, 39 people got a median 9.88 detections a second, and 34 of
them 9.5 or more. The 1,227 before the lock in the same session got 8.57, and 3 of
them 9.5 or more. Still no car had passed.

The new session keeps up with the camera. Its first page, at 16:40, shows 57.7 ms a
frame, 9.89 frames a second since the start, the clocks locked at 612 MHz, and 43
frames dropped (0.6 %), probably while the engine loaded: the number had not moved
on the next page. The first person was followed at 10.06 detections a second, and
all seven of their 4K pictures were saved.

Nobody passed for the first 12 minutes, and until someone does there is no page to
read. The frame rate can be had without one: sample the GPU's `load` file every
3 ms and count the bursts of work, one per frame. That gave 9.98 a second over 40 s.

Checked: the Orin's own systemd accepts the unit (`systemd-analyze verify`), the
panel's probe reads the real device, and the set-up script was dry-run with a
stand-in for `sudo`. The service was installed from the Orin's admin account the
same day, at 16:41 GMT: it is enabled, ran once without an error, and did not
disturb the running tracker. **Not yet seen:** a reboot.

Not changed: the power mode. The 25 W mode would let the GPU run at 918 MHz but
cap the CPU at 1,344 instead of 1,498 MHz, so it needs measuring first.

Found on the way: the same queue drops frames when `streettracker batch` reads a
video file faster than the detector can follow (58 of 120 in a test at three
times the detector's speed), although `FileSource` promises every frame.
`frames_dropped` now shows it. Fixed the next day
([below](#every-frame-of-a-file-only-the-newest-live-one-2026-12-26)).

## Timings of an enrich (2026-12-25)

The first enrich on the PC's fast cores, `session_20261221_162917`, was recorded while the
panel ran it: 8,083 vehicle snaps in 59.8 minutes.

| Step | Time | Per snap | Processor | Graphics card |
| --- | --- | --- | --- | --- |
| `alpr-run` | 23.5 min | 173 ms | 2.2 cores, the busiest thread at 93 % | 51 % busy at 810 MHz |
| `makemodel` | 15.8 min | 115 ms | 1 core, 95 % | 50 % busy at 1,410 MHz |
| `bodytype` | 9.7 min | 72 ms | 1 core, 89 % | 33 % busy at 210 MHz |
| `colour` | 9.7 min | 72 ms | 1 core, 89 % | 35 % busy at 210 MHz |
| The other four | 1.1 min | | | |

The four image steps took 436 ms a snap. A typical earlier enrich took 777 ms (the median of
six since November, from the dates of the files they wrote), and the one on 21 December
1,707 ms. So this one ran 1.8 times faster than usual and 3.9 times faster than the last. Why
21 December was so much slower than the others is still only partly explained.

**Where the time goes.** One thread does nearly everything, one snap at a time, and the
graphics card waits for it. The parts, timed in the real commands on a copy of 150 of the
snaps:

| Milliseconds a snap | `alpr-run` | `makemodel` | `bodytype` | `colour` |
| --- | --- | --- | --- | --- |
| Open the 4K picture | 35 | 29 | 29 | 29 |
| Find the cars in it | 72 | 50 | | |
| Find, save and read the plate | 43 | | | |
| Classify the car | | 14 | 7 | 7 |
| The whole snap, in this test | 151 | 93 | 37 | 38 |
| The whole snap, in the real run | 173 | 115 | 72 | 72 |

The real run is slower than the test, for two reasons:

- **The graphics card saves power.** `bodytype` and `colour` give it so little to do that it
  stayed at its idle clock from start to end. A crop takes about 25 ms there and 8 ms at a
  working clock. The other two steps slow down with the clock as well: `alpr-run` took 187 ms a
  snap in its slowest-clocked quarter and 166 in its fastest.
- **The jobs read the disk at low priority.** Task Scheduler gives the panel a low disk priority
  and its jobs inherit it. `cv2.imread` reads a snap in some 280 pieces of 4 KB, and at low
  priority that takes 9 ms longer on the same snaps, and up to 20 on snaps not read for days.
  Reading the file in one go costs nothing extra. `alpr-run` and `makemodel` already do, because
  Ultralytics replaces `cv2.imread` once it is loaded; `bodytype` and `colour` never load it.

`bodytype` and `colour` also open every snap, although 36 % have no car to classify. The
vehicle boxes that `makemodel` saved already say which (`SnapVehicleLocator.locate_cached`).

**What it could take.** Measured on snaps nobody had read that day, at the panel's priorities,
with four threads opening the pictures ahead:

| Milliseconds a snap | Now | Opened ahead |
| --- | --- | --- |
| `colour` alone | 72 | 15 |
| All three classifiers in one pass, finding the cars once | 259 | 80 |

The card then works at 1,920 MHz. (The 80 ms is from a session where 85 % of the snaps have a
car, against 64 % here.) With `alpr-run` opening its pictures ahead too (151 → 103 ms in the
December review's test), the same enrich should take about half an hour and write the same
results. It was built that evening and takes about 25 minutes:
[A faster enrich](#a-faster-enrich-2026-12-25).

The recorder and the tests are in `runs/perf/` on the dev box, with a README.

## A faster enrich (2026-12-25)

What came of the timings above (item 4 of the December 2026 review). The image steps opened
every 4K snap four times over, one at a time, while the graphics card waited.

- **Opened ahead.** `snap_assets.read_ahead` opens the next snaps on four threads and hands them
  over in order, holding eight at most (34 MB each). `alpr-run`, the classifiers,
  `makemodel-compare` and `makemodel-build-uk` use it.
- **Read in one go.** `snap_assets.read_image` no longer goes through `cv2.imread`, whose 280
  small reads a snap are slow at the panel's low disk priority. The pixels are the same.
- **One pass for the classifiers.** `streettracker classify` opens each snap once, finds its
  vehicles once and gives the crop to all three. It is one step of the enrich playbook, in place
  of `makemodel`, `bodytype` and `colour`, which stay as commands.
- **Not opened at all**, once the vehicle boxes are cached: a snap with no car to crop, about a
  third of them. That speeds up the single commands and any repeat.

Measured on a copy of the same session (`session_20261221_162917`, 8,083 snaps), at the panel's
low priorities, with every snap cleared from memory first (`runs/perf/copy_run.py`):

| | Before | After |
| --- | --- | --- |
| `alpr-run` | 23.5 min, 173 ms a snap | 12.9 min, 96 ms |
| Make, body type and colour | 35.2 min, 261 ms a snap | 10.5 min, 78 ms |
| The other four steps | 1.1 min | not touched |
| The enrich | 59.8 min | about 25 min |
| Graphics card, `alpr-run` | 51 % busy at 810 MHz | 54 % at 1,575 MHz |
| Graphics card, classifiers | 33-50 % at 210-1,410 MHz | 58 % at 1,905 MHz |
| Processor cores in use | 1 to 2.2 | 3.6 and 1.4 |

The image steps run 2.5 times faster. The pass takes 1.3 GB of graphics memory (`makemodel`
alone took 1.1) and 2.0 GB of the PC's.

**The results are the same.** Every file `classify` wrote was byte for byte the one the three
commands had written that afternoon: the predictions per snap and per track, the vehicle boxes
and the stopped vehicles.

`alpr-run` never gives exactly the same output twice, so it needs a comparison with itself. In
the full run the 471 reads at 0.80 confidence or more were the same, and so were the best reads
of all 184 cars that have one there. The same reads were marked as parked plates, as the wrong
plate colour and as UK-shaped. Of the 8,083 snaps 11 gave a different text, all below 0.75, and
18 a plate box that had moved, by one pixel in all but one. That is not the change's doing: on
those 18 snaps and 132 others, the old code was run four times and the new code four times, and
each run compared with every other. Two runs of the old code differed on 3 to 7 texts, two of
the new on 2 to 7, and one of each on 2 to 7.

**One difference, on damaged pictures.** `cv2.imread` gives the top part of a picture that was
cut short; reading in one go gives nothing, which is what `alpr-run` and `makemodel` already
did. Of the 549,700 vehicle snaps that have been through `alpr-run` three can't be read, all of
them empty files, so no saved result changes.

**Left.** `alpr-run` and `classify` still search every snap for vehicles separately (item 14 of
the review). Done two days later:
[One search for the vehicles in each snap](#one-search-for-the-vehicles-in-each-snap-2026-12-27).

## Small fixes from the December review (2026-12-25)

- **Plate-reading times.** `alpr-run` recorded `pipeline_ms` 0 for every snap without a plate (44 %
  of `session_20261221_162917`), because the timer only took its reading on leaving the block those
  snaps return from. It now gives the time so far. Don't average `pipeline_ms` over a session read
  before this without leaving out the zeros. It covers masking, detection and reading, not opening
  the picture.
- **The Orin's hourly snap clean-up** listed every file of every session ever recorded. It now
  remembers, in memory, each folder that held no 4K snap and lists it again only when the folder's
  date changes. It never goes by a session's age, because snaps left from before a week with the
  Orin off still have to be deleted. Timed on the Orin beside the live tracker, with deleting
  switched off: 3.8 s the old way, 2.0 s for the first sweep after a start and 0.2 s for each one
  after it. Of its 97 session folders 94 hold no 4K snap.
- **The panel's start-up line** always said "0 snaps": it asked for a total that doesn't exist.
- **The panel's recommendation cards** had dead buttons promising "one-click actions in Phase 2".
  They now name the playbook that does the job.
- **Descriptions** at the top of the panel's modules, the snapshotter and the showcase brought up to
  date. A showcase refresh takes about 20 s, not 60-90 s (68 sessions, 4,694 cars: 28 s for the
  first build, then 19 and 21 s; 19 and 20 s on the live site).

Merged as `04ecf47` (pull request 176). The panel and the showcase were restarted on it at 19:31 GMT.
The Orin pulled it at 20:01 GMT, and a panel roll at 20:43 GMT started it, closing
`session_20261225_162805` and opening `session_20261225_204312`. The shutdown took 2 s.

**The closed session, checked.** It ran for 4 h 15 min with the clocks locked: 9.97 frames a second
against 9.1-9.3 in the four sessions before it, and 44 of 152,638 frames skipped (0.03 %).
All 40 kept tracks are in `_data.json`. Its 141 4K pictures and 67 vehicle crops match the Orin by
name and size, with none damaged. It holds only 6 car tracks, about five cars: it was the evening of
Christmas Day. Looked at one by one, the vehicle tracks it dropped are the car parked on the drive,
dogs, garden shapes, and extra pieces of the cars that were kept (all within seconds of one), so no
car that the tracker saw was lost.

**Its enrich** was the first real one through `classify`, and the first with the corrected plate
times: 37 s for 27 vehicle snaps, every step and file in order, and no `pipeline_ms` of 0. No plate
passed the gate, as expected in the dark. It is far too small to test the 25 minutes estimated for
8,083 snaps, so the first full-size enrich still has to be timed.

## Every frame of a file, only the newest live one (2026-12-26)

**`streettracker batch` skipped most of a video file.** The queue between the reader and the tracker
threw away its oldest frame when it was full. That suits a camera, which can't wait. A file went
through the same queue, and a file is read many times faster than it can be tracked. Both versions
were tried on the dawn clip of 5 October (20 minutes, 11,890 frames), whose content is known from the
October analysis: 6 cars, all right to left, 3 people and a dog.

| `batch` | Frames tracked | Found |
| --- | --- | --- |
| before | 261 (2.2 %) | nothing |
| now | 11,890 (all) | 6 cars, all right to left, 3 people, 1 dog |

The reader of a file now waits until there is room (`runtime._frame_sender`). Don't use a `batch`
session made before this. The Orin's own sessions come from the camera, and lost frames only while
its tracker was too slow (see the clocks, above).

**From the camera, one frame waits instead of two.** Once the tracker falls behind, the queue is
always full, so every frame it takes has waited there. Simulated with the real queue code, 400 frames
at 10 a second for each row:

| Time per frame | Frames that may wait | Median wait | 90 % under | Lost |
| --- | --- | --- | --- | --- |
| 109 ms | 2 (before) | 146 ms | 188 ms | 35 |
| 109 ms | 1 (now) | 47 ms | 89 ms | 36 |
| 60 ms | 1 or 2 | 0.2 ms | 0.4 ms | 0 |

The same number is lost either way, but the frames that are left are 0.1 s fresher, and a snap is fired
by where the car is in the frame. With the clocks locked (59 ms a frame) nothing waits, so this is a
safety net.

**Frames are dated when they are read.** They used to be dated when the tracker got to them, which put
that uneven wait into the times of each track's path.

**True frame times.** `avg_infer_ms` was a moving average of about the session's last second. It is now
the mean of the whole session, and `frame_times` in `_meta.json` gives the median, 90th percentile,
maximum and mean of each part of a frame's time ([field notes](../session_files.md)). A session holds
millions of frames, so the times are counted in steps of 0.1 ms instead of being kept: 2 µs a frame, and
0.5 ms each time the summary page is rebuilt.

**Checked.** Of 18 faults put into the code on purpose, one at a time, each was caught by a test.

**Not seen yet:** the Orin running it. `session_20261225_162805` lost 44 of its 152,638 frames (0.03 %),
about as many as arrive while the model loads. A clearly higher share in the first session with this
code would mean that one waiting place is too few for this camera. `process` in `frame_times` should be
under 100 ms for at least 90 % of the frames.

## The tracker's own settings, without motion compensation (2026-12-26)

**The tracker read its settings from inside the Ultralytics package.** It was given the bare name
`botsort.yaml`, which means the package's own file, so an upgrade could have changed the tracks
without a word. The repo's `configs/botsort.yaml`, which the architecture page named as the tracker's
settings, was read by nothing, and three of its values were different (`track_high_thresh` 0.5,
`new_track_thresh` 0.6, `appearance_thresh` 0.25). That file has moved to
`src/streettracker/inference/botsort.yaml`, beside the code that now reads it by full path, and holds
the values the tracker has really been using: those of Ultralytics 8.4.51, which the Orin and the PC
both have. A test on the dev box compares it with the package's file, so an upgrade that changes,
adds or drops a setting fails there.

**Camera-motion compensation is off**, the one value that differs. For every frame it estimated how
the camera had moved since the last one, from up to 1,000 points in the picture, and moved every
track to match. On the Orin that takes 22.4 ms a frame (the median of 120 recorded frames, timed at
low priority beside the live tracker; 90 % took under 23.3), more than a third of the 60 ms a frame took
there. Pull request 179 says 10 ms, which is wrong: in that test OpenCV used all six cores (9.6 ms when
repeated). Ultralytics limits OpenCV to one core as it is imported, so the tracker never had the others.

**This camera doesn't move, even in wind.** There is no recording of a windy day, so the movement was
measured on the 4K snaps: pairs from one track, about 0.4 s apart, compared by where fixed things
across the road are. In pixels of the 896-pixel picture the tracker sees:

| Snap pairs | Pairs | Median shift | 99 % under |
| --- | --- | --- | --- |
| one from each hour that has a pair, 24 May to 26 December | 3,995 | 0.03 px | 0.27 px |
| the 60 windiest hours, by how far the leaves of the bushes moved | 2,220 | 0.04 px | 0.36 px |

In the 8,271 pairs measured in all, the largest shift that the fixed things agree on is 0.45 px.

**The tracks are the same.** Each frame was detected once and given to two trackers, one with the
compensation and one without, each running the live code with the live snap gate:

| Recording | Frames | Kept, on both sides | Snaps fired on the same frame |
| --- | --- | --- | --- |
| dawn, 5 October | 11,890 | the same 10 | 20 of 22 |
| evening, 4 October | 11,889 | the same 8 | 33 of 34 |
| daytime, 6 March, cut from several busy stretches | 4,256 | the same 53 | 246 of 260 |
| today, 10:17 to 10:47 GMT | 17,801 | the same 5, as the live tracker had | 22 of 22 |

"The same" means one to one, with the same class and direction. Their boxes are at most 0.6 px apart,
and at dawn and in the evening the other snaps moved by one frame. The March clip is an older recording of
this street, reduced to the tracker's picture size and rate. What differs there comes from three doubtful
detections: a parked car, a person at the far end of the street, and a bus reported as a bus and a truck
at once. Each time it was the tracker with the compensation that lost the object.

Those recordings hold few cars at a time, so three busy hours were replayed as well. The recorded path
of every track, with its own picture and a detector's small errors, was drawn into a quiet recording, so
who is who is known:

| Picture | Tracks | One identity throughout, with / without | Identity changes, with / without |
| --- | --- | --- | --- |
| still | 565 | 556 / 556 | 19 / 19 |
| shaken, 0.6 px a frame | 565 | 556 / 556 | 19 / 19 |
| shaken, 1.5 px a frame | 412 | 405 / 404 | 17 / 16 |
| shaken, 4.5 px a frame | 208 | 203 / 203 | 7 / 10 |

Even with the picture still, the compensation saw the camera move by more than 1 px on 50 of the 108,000
frames, once by 13.6 px, each time with a vehicle in view.

**A camera that really shook would need it.** The dawn clip was shaken too. At 0.6 px a frame, more than
the largest shift ever measured, nothing changed, down to the frame each snap fired on. At 1.5 px the
same 10 tracks were kept, but with 22 snaps instead of 24, and a person 12 px wide at the far end of the
street was picked up 4.6 s later. At 4.5 px it was still the same 10, with 28 snaps instead of 33. So turn
it back on if the camera ever moves to a mount that sways.

**The real command agrees.** `batch` was run over the March clip with the code before this change and
after it: the same 53 tracks, their lengths within 0.7 px, and 62 ms a frame instead of 75 with ten
copies running at once on the PC.

**The frame queue from this morning, seen on the Orin.** Its first session,
`session_20261226_101309`, lost 35 of its 33,493 frames in 56 minutes, 33 of them in the first two minutes,
while the model loads. A frame took 60 ms (median; 90 % took under 64) and waited 0.3 ms, so one waiting
place is enough.

**Live on the Orin since 11:09 GMT the same day**, in `session_20261226_110944`. Its first 6,402 frames
(11 minutes, read at 11:20 GMT) against the whole of the session before it:

| | With compensation | Without |
| --- | --- | --- |
| `infer`, median | 58.5 ms | 34.3 ms |
| `infer`, 90 % under | 61.5 ms | 34.9 ms |
| `process`, the whole frame, median | 60.1 ms | 35.9 ms |
| `process`, 90 % under | 63.2 ms | 36.6 ms |
| Processor use, share of one core | 48 % (the whole session) | 23 % (45 quiet seconds) |

It lost 30 frames, about as many as the session before it lost while the model loaded. Over the whole
session (284,791 frames in 8 hours) a frame took 30.8 ms (median; 90 % took under 35.9), and one more
was lost.

## One way to read session files, one copy of each helper (2026-12-26)

Item 8 of the December review. It is a clean-up: no command prints, writes or serves anything
different.

**Reading.** File names built by hand went from 44 lines to one (a path on the Orin), search patterns
from 13 to none, and hand-written JSON parsing from 61 lines to five: three inside `common/fileio.py`, the
settings file (`common/config.py`) and another program's output (`model-release`). `require_json` and
`require_jsonl` are new. The old code sometimes did without a damaged file and sometimes stopped at it,
and nothing said which was meant. Now the reader's name does
([which one to use](../../CLAUDE.md#architecture)). Four readers in `common/output.py` that only tests
used are gone.

**One copy of each:**

| What | Where it is now | Copies before |
| --- | --- | --- |
| point in polygon | `common/geometry.py` | 3 |
| box overlap | `common/geometry.py` | 2 |
| direction names | `common/schema.py` | 3 |
| out-and-back pairing and its chance control | `analysis/round_trips.py` | 2 |
| speed calibration | `analysis/calibration.py` | 3 |
| register rows by plate, results by track | `analysis/track_results.py` | 3 |
| the saved plate crop of a read | `analysis/alpr/base.py` | 2 |
| logos, page rendering, picture serving | `web/pages.py` | 2 |
| the register steps of rescore, relabel and platecheck | `control/playbooks.py` | 3 |

`src/` is 330 lines shorter.

**How old and new were compared.** First, what each reader does with a missing, empty, cut-short or
zero-filled file was pinned with tests (165 in `tests/test_damaged_session_files.py`). They pass on the old
code and on the new. Then both versions ran on copies of the sessions:

| What ran | On | Result |
| --- | --- | --- |
| the showcase: car list (4,694 cars), `/stats`, 40 pages and other answers | all 71 sessions | the same |
| car list, `/stats`, gallery, and 61 of the pictures it links | the real sessions, read-only | the same |
| `vehicles`, `people`, `dvsa-label`, `dvsa-apply` | all 71 | same files, same printed lines |
| `alpr-score`, `alpr-report`, `alpr-label`, `recolor` | the 12 smallest | the same |
| `vehicles --across`; `recover-session` on sessions made unfinished | 12; 8 | the same |
| the six steps of enrich, `alpr-colour`, `alpr-rescore`, a corpus build, `makemodel-compare` | one session, 277 vehicle snaps | the same, except the plate detector's rounding (below) |
| the panel: pages, pictures, refused paths, the steps of its playbooks | up to 71 | the same |
| the three point-in-polygon tests | 6.9 million real points | the same |

`dvsa-label` was given a stand-in for the register, so it looked nothing up.

**Plate reading was never repeatable to the last digit.** As it starts, ONNX Runtime times several ways to
run the detector on the graphics card and keeps the fastest, so two runs can round differently. The *old*
code, run twice over the same 150 snaps, gave 134 different detection confidences (by up to 0.0008) and one
box a pixel wider. Now and then that changes which of two near-equal reads is a car's best. With the choice
fixed (`cudnn_conv_algo_search` set to `DEFAULT` in `preferred._gpu_first_providers`, for the test only) old
and new agreed in everything but the timings and one character's probability, by 0.0001. Do the same
before comparing two versions of `alpr-run`.

**What can differ**, only for files that our tools have never written:

- A file whose bytes aren't UTF-8, or whose JSON has the wrong shape, now counts as damaged in some readers
  that used to raise.
- In a folder holding the files of two labels, `dvsa-apply`, `recolor` and the corpus builder take the
  folder's own, then the first in the alphabet. They used to take whichever came first.
- If a results file listed a track twice, `/stats` would use the last row, as `vehicles` and the car list
  do. It used the first.
- The snap planner's polygon test no longer adds `1e-12` to a division. It matters only for a point exactly
  on an edge.

**Found, and left alone.** The pattern `*_events.jsonl` also matches `_ir_events.jsonl`. In a session with an
IR log and no events log, `dvsa-apply` and `recolor` would replace `_data.json` with the IR rows. All 71
sessions here have their events log.

## Old tools retired (2026-12-26)

Item 9 of the December review: six tools and modes that nothing used any more. `src/` is about 2,600 lines
shorter and the tests about 1,460. What the remaining commands print and write is the same as before.

| What went | Lines of `src/` | Why | What does the job now |
| --- | --- | --- | --- |
| `alpr-label`, `alpr-score`, `alpr-report` | 927 | No session held any of their files | the audit set (`.claude/audit_e12.py`) |
| `makemodel-train`, the CompCars trainer | 559 | Its model scored 98.8 % on CompCars and about 1 % on this street | `makemodel-train-uk` |
| `recolor`, `debug-color` | 363 | They worked on the colour vote (`color`), which nothing should use; `recolor` also rewrote the records | `colour` |
| Two old snap modes: right half, and peak/decay | 306 | The road polygon replaced them | `snapshot.snap_gate` |
| `vehicles --across` | 229 | Last run on 1 June | the showcase, which merges all sessions live |
| The second plate reader (YOLOv8 + EasyOCR): `alpr-run --pipeline bespoke` and `--ablation` | 218 | It added no useful reads | `alpr-run` |

**Live since the same day**, as `703a49f`: on the PC from 19:05 GMT, and on the Orin from 19:08 GMT, in
`session_20261226_190809`. All 9,401 showcase pages and panel answers came out byte for byte as before the
restart, except the training page, which is different at every load. On 60 snaps, enrich's steps gave the
same plates, confidences and predictions before and after. To go back on the PC, stop the panel and the
showcase, then `git checkout e96a7b5` and `uv sync --extra alpr --extra dev`. On the Orin,
`git checkout 996c9b1` and restart.

**To get something back**, take it from the last commit that had it, `e96a7b5`: `git show e96a7b5:<path>`. That
includes the second reader's weights, `src/streettracker/analysis/alpr/models/license_plate_detector.pt`
(6 MB).

**What changes in use:**

- **Six keys under `snapshot` in `camera.json` are refused**: `max_snaps_per_track`, `refire_growth_factor`,
  `decay_ratio`, `plateau_frames`, `max_wait_frames` and `exit_margin_frac`. The Orin's file held the first two,
  at their default values. They were taken out on 2026-12-26 at 18:06 GMT, before this code went there and
  without a restart: the code then running read the same settings from the file before and after. The
  backup is `camera.json.bak.20261226T180607Z`. Every older backup still has them.
- **Without a `snap_gate` no vehicle is photographed**, and the runtime warns as it starts. It used to fall
  back to an old mode.
- **No snap is taken as a track ends.** The old code could take a last one there for a vehicle that had none.
  With the live settings it never did.
- `alpr-run` needs no `--pipeline`. It still accepts `--pipeline preferred`, because a panel started before
  the change passes it.
- `makemodel` refuses a checkpoint that isn't one of ours (`... is not a UK make model`).
- EasyOCR and the eight packages only it needed are gone from the PC's `.venv`.

**How old and new were compared.** On copies, with both versions side by side:

| What ran | On | Result |
| --- | --- | --- |
| the snap planner, every decision of its three paths | the 110,125 tracks recorded since 4 October, with the live gate; about 19,000 of them with two other gates; 152,306 made-up ones. 28 million frames | the same |
| a live session, with a stand-in camera answering the snaps | 42 s of recorded traffic, 12 tracks | the same 48 decisions to snap in the same order, the same 41 pictures |
| `batch` | 80 s of daylight video, 8 tracks kept | the same |
| `alpr-run`, `alpr-rescore`, `alpr-colour`, `dvsa-label`, `dvsa-apply`, `vehicles` | 150 snaps | the same, but for one character's probability (by 0.0001), which the old code also changes between two runs of its own |
| `classify`, `makemodel --only-changed`, `bodytype` | 313 snaps | byte for byte the same |
| a corpus build, a small training run and `makemodel-compare` | that session | the same, the trained weights included |
| `vehicles`, with and without fuzzy matching | 9 sessions | byte for byte the same |

`dvsa-label` was given a stand-in for the register, so it looked nothing up. Sixteen faults planted in the
planner and the runtime were each caught by a test.

**Left alone, because they are data.** 16 early sessions hold the second reader's crops
(`alpr_crops/bespoke/`, 42,556 files, 347 MB), and the output root a `cross_session_repeats.json` from 1 June.
Nothing reads either.

**Found on the way: some 4K snaps of people were overwritten.** It was older than this work, and was fixed
next (below).

## Every 4K snap keeps its file (2026-12-26)

A snap's number is part of its file's name (`person_40_main_3.jpg`), so when a number is used twice, the
later picture replaces the earlier one. The snap planner could use one twice in two ways:

| What happened | Losses it explains, of 88 in the Orin's journal (25-26 December) |
| --- | --- |
| The trigger and pipeline paths left the door's snaps out of their count. When someone came out of the door and walked up the road, the road snaps took the door snaps' numbers. | 80 |
| The count started again when a track ID came back. The tracker remembers a lost ID for 30 frames (`track_buffer`), but the runtime closes its track after 15 (`max_misses`). The second track's snaps took the first one's numbers. This could happen to a car too. | 8 |

**How much was lost.** Of the 798,148 snaps the camera gave from the evening of 20 July, when the door path
went live, 65,205 are not on disk: 8.2 %. Nearly all are of people, which makes it about 15 % of the snaps
taken of them. From 1 June to that day it was 0.6 %, when only the second fault was there. It hit tracks
with no record too, such as cars stopped in the road. In the three closed sessions the journal still
covers, the snaps written over account for every missing file (22, 15 and 50). They can't be recovered. The
records alone show a number taken again for 19.5 % of the people since 4 October, but that is a minimum:
they can't show it when the highest number is the one taken again.

**The fix.** Every path now takes its number from one count per track ID (`SnapPlanner._next_index`). The
count isn't cleared when the track closes, so it lasts as long as the file names do: the session. Which
snaps are taken, and when, is the same as before.

**What changes in use:**

- A week's session keeps about 2,000 more pictures (2.6 GB), so a pull has about 8 % more to copy.
- An ID can still have two records. Its snaps now run on from one to the other, and each record lists its
  own. Before, both could list the same file.

**How it was checked:**

| What ran | On | Result |
| --- | --- | --- |
| the old and the new planner side by side | the 114,291 tracks recorded since 4 October | the same 387,192 snaps at the same moments. About 31,000 of them had a number already used in the old planner, none in the new. The number changed only for tracks with both road and door snaps, and for an ID that came back |
| a live session, with a stand-in camera that puts a serial number in every picture | two stretches of 42 s of recorded traffic, each with people at the door and an ID that came back | the same 18 and 30 pictures taken. The old code lost 4 in each. The new code lost none, and the records list every file once, in the order taken |
| the tests, with the new count broken in six ways | | each one caught |

**Live on the Orin since the same evening**, as `f888e37`, from the panel roll at 19:46 GMT, in
`session_20261226_194635`. `camera.json` stayed as it was, and nothing on the PC runs this code. The session
that closed was the last with the fault: 27 pictures taken, 26 on disk. To go back, `git checkout 703a49f` on
the Orin and restart.

## A lighter gallery and a faster refresh (2026-12-26)

Item 10 of the December review. The gallery shows the same cars in the same order with the same details, and
every other page answers as before.

| 73 sessions, 4,694 cars, 2,852 of them regulars | Before | After |
| --- | --- | --- |
| A refresh with nothing new | 19.4-21.8 s | 1.9-2.2 s |
| A refresh with a new week-long session | as long | about 3 s |
| The first build after a start | 29.9 s | 28.4 s |
| The gallery page, size | 5.96 MB | 0.81 MB |
| Page elements when it opens | 93,344 | 2,679 |
| From asking for it to loaded | 1.6-1.9 s | 0.2 s |
| of which the server's answer | 0.8 s | 0.1 s |
| One letter typed in the search box | 37-40 ms, on a phone's width 27-29 | 6 ms |
| The showcase's memory | 1,766 MB | 1,744 MB |

The page was measured in Edge without a window, as the median of five loads, 1440 pixels wide and 390.

**The refresh.** Of those 20 s, 16 went into `build_vehicles`, over sessions that had not changed.
Keeping its result per session isn't enough, because a session's cars also depend on the others: under the
combined gate, a plate read on one track counts once a second track anywhere has read it. So
`build_vehicles` became two functions. `read_cars` does everything that needs the session's files, and
notes for each read which plates still need support. `group_cars` takes the plates that have it, and is
quick. The gallery keeps both results per session. A new week-long session is read once, and changes
the support in six to nine others, which are grouped again without being read.

**The pictures.** A card links only pictures that are on disk, and `pull --crops-only` adds pictures
without touching a JSON file. Listing every folder at each refresh would find them, and is what the site
must not do. The folder's own date shows it too, with one catch: of 400 files added in one go,
about 300 left the date as it was. So the date is trusted only once the folder has been still for a minute.

**The page.** The server used to write out a card for every car, and a second one for every regular. It now sends a
row of values per car, and the page's script draws the cards as they are needed. Copying the cars for the
page took the server 0.5 s, because `dataclasses.asdict` copies everything inside as well. A plain dictionary
of the fields takes a tenth of that. The page also notes how many cards it had: without that, Reload got
no further down than the second hundred, in Chrome and in Edge.

**How old and new were compared:**

| What ran | On | Result |
| --- | --- | --- |
| the old and the new list of cars | all 73 sessions | byte for byte the same (19 million characters) |
| a refresh against a rebuild from nothing | the real sessions: a long one taken away, and back; every fourth taken away; two other plate gates, and the real one again | the same each time |
| the two sites side by side | 10,016 addresses: every car's page and answer, `/stats`, `/people`, `/schedule`, 600 pictures | the same, but for the Refresh button's tooltip |
| the two galleries in a browser | the text, links, badges and pictures of all 7,546 cards; 784 searches under the filters; stars; scrolling to the end; Back and Reload; at both widths | the same |
| the tests, with the new code broken in 44 ways | | each one caught |

**What changes in use.** The browser's own Find (Ctrl+F) sees only the cards drawn so far. The search box covers
every car.

**One size for every picture**, added after the comparison above, so the cards no longer look exactly as before.
The pictures were meant to be 16:10, but the box grew with any taller photo: on 823 of the first 900 cards, each
by its own amount. One square photo stretched its card and left a gap under the rest of the row. The box is now
4:3 whatever the photo. Most photos are close to that shape, so it hides 12 % of a photo on average, where 16:10
would hide 20 %. On a desktop a card is now 278 pixels high, and 22 more for each further line its name needs,
where it was anything from 265 to 501. The rail of regulars is 292 pixels high where it was 482.

**Left alone.** Folding the spellings of a plate together across all sessions takes 0.8 s of a refresh.
rapidfuzz can do it on all cores in 0.1 s with the same answers, but that way is slower for the small groups
inside one session, and two ways of doing it aren't worth 0.7 s.

## No 4K snaps of a track that is out of sight (2026-12-27)

A track stays open for 15 frames after the tracker last saw it, in case it comes back. In that time it went
on asking for 4K snaps, as if it were still where it was last seen. That caused two faults:

- **Wasted snaps.** They took up the camera's two slots, and very few gave a plate.
- **Late snaps.** A snap takes about 0.6 s to arrive. One asked for shortly before the track closed arrived
  after its record had been written, so the file was on disk and no record named it. Nothing then said where in
  the picture to look: `alpr-run` took the biggest vehicle on the road, and the classifiers left the snap out.

**How many there were**, in the 24 sessions since 4 October:

| 4K snaps of tracks that have a record | Cars, vans, buses | People | Bicycles, motorcycles, dogs |
| --- | --- | --- | --- |
| On disk | 172,555 | 152,812 | 8,774 |
| Late: in no record | 5,273 (3.1 %) | 1,678 (1.1 %) | 858 (9.8 %) |
| In a record, but asked for after the last sighting | 7.6 % | 2.5 % | 19 % |

**What they were worth.** A usable read here is UK-shaped, at confidence 0.80 or more, and not a suspect. The
last column compares it with the plate the same car showed while it was in view.

| Snaps of cars, vans and buses, asked for | Number | With a usable read | Read as another plate |
| --- | --- | --- | --- |
| in view | 154,424 | 8.4 % | 156 of 5,797 |
| after the last sighting | 12,698 | 0.5 % | 28 of 45 |
| after the last sighting, and late | 5,255 | 0.2 % | 1 of 1 |

Of 61,787 cars, 6,212 have a plate that counts. Without these snaps it would be 6,191. For people the snaps
were worth a little more. In a sample of 90 for each place, someone was still close to the last box in 52 % of
them in front of the door, in 26 % on the road and in 19 % at the door itself, where a snap taken in view shows
someone in 97, 97 and 77 %.

**The fix** has two parts:

1. Only a track seen on the current frame can ask for a snap (`runtime._probe_visible_tracks`). This holds for
   the triggers, the pipeline and the door. When the detector misses a car for a frame or two, the car asks
   once it is seen again.
2. A track stays open while one of its snaps is on its way (`BufferedTrack.snaps_in_flight`), which is never
   more than the 5 s the camera is given. Shutdown and a change to infrared wait for the last snaps before they
   close the tracks. Few tracks need this after the first part: by the camera's timings, about 27 of the 308,603
   snaps asked for in view would still have been late, plus any under way when a session was stopped. With it,
   every snap that lands for a track that is kept is in that track's record.

**What changes in use:**

- A session has about 7 % fewer 4K pictures. The camera's two slots are free sooner, so tracks in view should
  get between 0.3 and 7 % more. That comes from a simulation of four December sessions, and the range is wide
  because the records don't show how often the detector missed a car for a moment.
- A few tracks had no other pictures and will now have none: 0.07 % of the cars, 0.2 % of the people, 0.6 % of
  those who used the door (8 of 1,333) and 2.5 % of the bicycles, motorcycles and dogs.
- In `snap_stats`, `time_in_band_ms_per_track`, `pipeline_throttled`, `pipeline_budget_exhausted` and
  `blur_skipped_frames` come out lower, because they no longer count frames on which the track wasn't seen.
  Don't compare them across this change.
- Stopping a session can take up to 5 s longer.

**How it was checked:**

| What ran | On | Result |
| --- | --- | --- |
| the old and the new code, each in a live session with a stand-in camera that is slow for one picture in eight and fails for one in twenty | six stretches of 40 s of recorded traffic, stopped in the middle of it | the old code asked for 187 pictures, 4 of them after the last sighting, and left 12 out of the records. The new code asked for 179 and left none out, and its records list 168 pictures against 160 |
| the tests, with the new code broken in 12 ways | | each one caught |

**Live on the Orin since the same morning**, as `2967dbc`, from the panel roll at 08:48 GMT, in
`session_20261227_084838`. `camera.json` stayed as it was, and nothing on the PC runs this code. By 09:59 GMT 45
vehicles and 27 people had passed. All their 238 pictures are in their records, and none was asked for after the
last sighting. The old code showed the fault on one car in nine. To go back, `git checkout f888e37` on the Orin
and restart.

## The PC's scheduled tasks and CI's versions, kept in the repo (2026-12-27)

Item 11 of the December review. StreetTracker depended on two things that the repo didn't hold.

**The two scheduled tasks** that start the showcase and the control panel at logon were only in the PC's Task
Scheduler, and the scripts they ran only in its `.claude/` folder, which git ignores. Now `streettracker
autostart` creates both tasks from `control/autostart.py`, or brings them up to date, and `--check` says what
differs. [Rebuilding the PC](../deployment.md#rebuilding-the-pc-step-by-step) lists the other steps. The
tasks keep the settings they had. What they start is new, for two reasons:

- The old scripts were VBScript, which Microsoft is taking out of Windows. It will be
  [off by default](https://techcommunity.microsoft.com/blog/windows-itpro-blog/vbscript-deprecation-frequently-asked-questions/4581478)
  from Windows 11's 2027 feature update on. Both sites would then have stopped starting.
- Stopping a task left its site running, because Task Scheduler ends only the process that it started itself.
  Each restart needed the site's other processes ended by hand.

`control/run_site.py` takes their place. The two compared, on a copy of the repo with other ports:

| | Old | New |
| --- | --- | --- |
| Windows that open at the start | none | none |
| The site's log while it runs | empty | what the site has printed |
| The log of the run before | overwritten | kept beside it |
| Left when only the task's own process is ended | 6 of 7 processes, and the port taken | nothing after 0.1 s |

**CI** installed the newest version of every package, on the newest machine image, with the newest uv. A
release could turn it red with no change here, and it tested versions that the PC doesn't have. By its last
run before this:

| Package | PC and `uv.lock` | CI |
| --- | --- | --- |
| opencv-python-headless | 4.13.0.92 | 5.1.0.95 |
| torch | 2.12.0 | 2.14.1 |
| ruff, mypy | 0.15.13, 2.1.0 | 0.17.8, 2.5.0 |
| pytest, pytest-asyncio | 9.0.3, 1.3.0 | 9.2.0, 1.5.0 |

Now `scripts/ci_install.sh` installs each package at its version in `uv.lock`. It fails if a job names a
package that the lock doesn't have, or if the lock no longer matches `pyproject.toml`. `ci.yml` fixes the
machine image, the two actions and uv. The new versions of the actions also end GitHub's warning that the old
ones were made for Node 20. What stays open: GitHub updates the programs on the image, such as the Chrome that
the gallery's tests use.

**How it was checked:**

| What ran | Result |
| --- | --- |
| both launchers, started by a Windows service as the tasks are, and then only their first process ended | the table above. A console program started the same way without the new launcher's flag did open a window, so a window would have been seen |
| the new launcher inside another job object, as it is under Task Scheduler | ends all it started, and nothing else. uv's own launcher makes such a job too, and warns in the site's log when Windows refuses it. The logs of the running tasks have no such warning |
| the definition of both tasks, given to Windows for validation only | accepted |
| `autostart`'s comparison with the PC's present tasks | they differ in what they start, their description and one working folder |
| CI's two package lists, resolved for its Linux machine | every version is the lock's |
| the tests, with the code broken in 29 ways | each one caught |

**Live on the PC since the same morning**, 08:45 GMT. Under the real Task Scheduler it does what the tests
showed:

| What ran | Result |
| --- | --- |
| both tasks, started three times | the panel answers after 4 s, the showcase after 31 to 35 s, as before. No window opens, and the logs hold what the sites printed |
| `Stop-ScheduledTask` on each | within 2 s its 7 processes are gone and its port is free |
| `Stop-ScheduledTask <name>; Start-ScheduledTask <name>`, the line for a restart | both sites come back |
| every page and answer of the two sites (9,401), before and after | the same, but for the panel's training page, which is different at every load |
| the panel's **roll**, its first job under the new launcher | the Orin's tracker restarted and the closed session was pulled |

The start at logon is the one thing still to be seen, at the PC's next restart. The trigger is the one the tasks
had before.

To go back, stop each task, register its old definition and start it. The two definitions are on the PC, in
`runs/backups/scheduled_tasks_2026-12-27/`, with the steps. The scripts that they start are still in `.claude/`.

## Security updates of five network packages; the big ones wait (2026-12-27)

There are newer versions of OpenCV, PyTorch and most other packages. What they would bring was checked in their
release notes, in the public list of known security holes ([OSV](https://osv.dev)) and by measurement. Five small
ones were worth taking at once:

| Package | Was | Is | What it does here | Known holes before |
| --- | --- | --- | --- | --- |
| aiohttp | 3.13.5 | 3.14.5 | serves both sites and the Orin's page, fetches the 4K snaps | 31, of them 12 high |
| urllib3 | 2.7.0 | 2.8.1 | carries the DVSA lookups | 3, of them 2 high |
| certifi | 2026.4.22 | 2026.11.20 | the certificates that the lookups trust | 1, critical |
| multidict | 6.7.1 | 7.1.0 | part of aiohttp | 1 |
| yarl | 1.24.2 | 1.25.1 | part of aiohttp, which needs the newer one | none |

The new versions have none. Two kinds of hole could have mattered here:

- **From the home network.** The panel and the Orin's page answer every device on it, and one of them could have
  used up their connections or their memory. The Orin's page runs inside the tracker, so it would have taken the
  tracker with it.
- **On the way to the DVSA.** certifi still trusted an authority whose keys had been stolen. With one of those,
  someone between this PC and the DVSA could have read our login.

None of the five touches a picture, so plate reads and predictions can't change.

**How it was checked**, with the new versions in a folder of their own, before anything was installed:

| What ran | Result |
| --- | --- |
| the tests, on the PC | 2,289 passed. CI had passed with the same versions that morning, just before its versions were fixed |
| the showcase twice at the same moment, with the old and with the new versions | all 9,395 pages and answers the same |
| the panel with the new versions | every page answers, and it still refuses an unknown job and a broken request |
| the connection to the DVSA and to its login server | certificates accepted, as before |
| a dry run of the install | these five change, nothing else |

**Live on the PC** since 10:22 GMT the same day. All 9,401 pages and answers of both sites came out as before, but for
the panel's training page, which is different at every load. So did an enrich of 60 pictures, and 300 pictures from
the gallery.

**Live on the Orin** since the panel roll at 10:35 GMT, in `session_20261227_103537`. The five were installed there by
name ([how](../deployment.md#updating-single-packages-on-the-orin)), because a bare `uv sync` can break PyTorch there.
The tracker's own code didn't change. Before the install, the old and the new versions ran beside the tracker, the new
ones from a folder of their own:

| What ran on the Orin | Old versions | New versions |
| --- | --- | --- |
| 4K pictures from the camera, with the tracker's own code: one alone, two at once, and with pauses of up to 17 s | 11 of 11 landed | 11 of 11 landed |
| 41 requests to the tracker's page: pages, pictures, parts of pictures, files outside its folder | | the same answers as the page then running |
| the whole tracker loaded, with PyTorch, TensorRT and Ultralytics | | works |

After the restart the log's first minute was the same as that morning's, line for line. In its first five minutes the
tracker fetched 28 pictures. All of them landed whole, in 0.63 s each (median), against 0.67 s in the session before.

To go back on the PC: `git checkout cdab4b3 -- uv.lock`, then sync. On the Orin: `uv pip install --python
.venv/bin/python --no-deps aiohttp==3.13.5 certifi==2026.4.22 multidict==6.7.1 urllib3==2.7.0 yarl==1.24.2`, then
restart.

**What waits, and why:**

| Update | Why not now |
| --- | --- |
| OpenCV 4.13 to 5.1 | Its own functions take 17.5 of the 200 ms that an enrich spends on a picture (6.8 in `alpr-run`, 10.7 in `classify`). Its speed-ups are for AVX-512, Arm and RISC-V processors, and the PC's has no AVX-512. On the Orin it would take FFmpeg, which reads the camera, from 5.1 to 9.0 |
| PyTorch 2.12 to 2.14 | For CUDA 12.6 it comes with the same convolution library (cuDNN 9.10.2). A CUDA 13 build would take away the files that the plate reader's ONNX Runtime uses from PyTorch's folder. JetPack 6 has no build after 2.11 |
| Ultralytics 8.4.51 to 8.4.262 | Two boxes may now overlap by 0.5 instead of 0.7 by default (8.4.208). `alpr/fullframe.py` and `alpr/precrop.py` don't set it, so the vehicle boxes could change. Its repair of the tracker's second matching step (8.4.90) does nothing here: that step takes detections between 0.10 and 0.25, and our detector gives none below 0.30 |
| Pillow 12.2 to 12.3 | The serious holes are closed only in 13.0, which needs Python 3.11. It opens nothing but our own camera's pictures |
| filelock, fsspec, onnx, setuptools | They have known holes too, but nothing from outside reaches them |

The code is ready for the first two: until that morning CI ran the tests with OpenCV 5.1 and PyTorch 2.14, and they
passed. They belong to the move to Python 3.12, all at once, with plate reads and predictions compared before and
after. Python 3.10 had its last release on 1 October 2026. PyTorch 2.15, Pillow 13 and ONNX Runtime 1.24 need 3.11, and
NumPy 2.5 needs 3.12. On the Orin the move takes JetPack 7, which has no PyTorch build yet
([plan](../deployment.md#jetpack-7-upgrade-plan)).

## The longest functions split (2026-12-27)

Item 12 of the December review. Twenty-one functions were over 100 lines and ten over the complexity limit of 15, 23 in
all, and `web/stats.py` and `control/introspect.py` each covered several subjects. All but two of the functions are now
steps with names, and the two modules are split by subject. Nothing they do has changed, but for the two details below.

| | Before | After |
| --- | --- | --- |
| Functions exempt from the complexity limit (`# noqa: C901`) | 10 | none |
| The longest function with logic in it | 204 lines | 100, of which 27 are its description |
| `web/stats.py` | 1,128 lines | 287, with `stats_tally.py` (what one session adds), `stats_patterns.py` (arrival waves) and `stats_speeds.py` |
| `control/introspect.py` | 994 lines | 66, with `local_sessions.py`, `training.py` (corpora, models, training runs), `recommend.py` (the two cards) and `read_cache.py` |

Two functions are still over 100 lines: the summary page's template (`common/summary.py`) and `alpr-run`'s list of
arguments. Neither has any logic to split.

**What differs:**

- `dvsa-label` with a negative `--limit`, which never looked anything up, no longer prints a count of lookups.
- `pull` looks at each file it fetched once, to see whether it arrived whole. It used to look twice.

**How it was checked.** First came 113 tests for branches that no test reached; they passed on the old code. Then the
old and the new code ran side by side:

| What ran | Result |
| --- | --- |
| ten of the functions, on thousands of random inputs each | the same answers |
| the code that only moved to another file, by its syntax tree | unchanged |
| `alpr-run` on 150 pictures and what follows from it, a corpus build with a small training run and a head-to-head, `classify` | the same files, but for running times and file dates |
| `vehicles`, `people` and `dvsa-label` (with a stand-in for the register) on 19 sessions from May to December | the same files |
| the showcase on every session: all 9,420 pages and answers, `/stats` in mph and in px/s, and again after a refresh | the same bytes |
| the panel: its pages, and 204 requests for playbooks and jobs, good and bad | the same |
| `pull` from a stand-in device with damaged and lost files, 400 times; `model-release` in 16 situations, with a stand-in for GitHub | the same |
| the snap planner on every recorded path | the same decisions |
| the live runtime on recorded traffic with a stand-in camera, and `batch` on a clip | the same pictures, byte for byte, and the same records; the live ones' clock times are up to 28 ms apart |

Then 77 faults were planted in the split functions, one at a time, each in a throwaway copy of the code. The tests
missed 16 of them. With 14 more tests, and four that now check more, they catch all 77. Two of the 77 also
restarted the live tracker: see [the next section](#no-test-leaves-this-pc-2026-12-27).

One plate confidence differed by 0.0001 between two runs. The old code differs from itself by as much
([why](#one-way-to-read-session-files-one-copy-of-each-helper-2026-12-26)).

Two of these comparisons proved nothing at first: one gave `classify_vehicle` directions that it doesn't know, and one
called the planner with its arguments in the wrong order. The old and the new code then failed in the same way, and
that looks like a match. Counting the different answers showed it, so count them in any comparison like this.

## No test leaves this PC (2026-12-27)

On the afternoon of 27 December the tests of the control panel restarted the live tracker three times, at 13:34:07,
13:34:54 and 13:39:59 GMT.

**How.** To see whether the tests notice a fault, 77 of them were planted in throwaway copies of the code (the section
above). Two of those took away the panel's own checks on a roll: one the confirmation, the other that the tracker is
recording. The tests that ask for such a roll noticed, as they should. But nothing else stood between the panel under
test and the Orin. Its host and key are the real ones unless a test says otherwise, so the roll that should have been
refused was carried out: `sudo -n systemctl restart streettracker.service`. Without a planted fault no test tried to
reach the Orin; all 2,416 were watched.

**What it cost.** About 40 seconds of recording, 12 to 14 for each restart, and a session in four parts:
`session_20261227_103537` (three hours, 268 tracks), `session_20261227_133410` (45 seconds, 3 tracks),
`session_20261227_133457` (five minutes, 3 tracks) and the live `session_20261227_134002`. The three closed ones have
all their files. Nothing was fetched to the PC, and no other fault tried to leave it.

**What stops it now** is `tests/isolation.py`, switched on by `tests/conftest.py`:

| Way out | What happens |
| --- | --- |
| A test starts `ssh`, `scp`, `sftp` or `gh` | refused |
| A test starts `schtasks`, which could replace the PC's two scheduled tasks | refused |
| A test looks up a name or connects to an address outside this machine: the DVSA, where a lookup costs money, the camera, GitHub | refused |
| A program that a test starts looks for `ssh`, `scp`, `sftp` or `gh` | not found on Windows, because their folders are taken off the PATH |
| The code hides the refusal, as the panel's poller does with any error | the test fails as it ends, and says what was tried |

It holds for the whole run instead of test by test, because a thread can outlive its test, and the restart ran in one.
The panel under test also has a device that doesn't exist (`orin.invalid`).

**What it can't see:** the video streams that OpenCV opens, and the connections that a program started by a test makes
itself. Outside Windows such a program would also find `ssh`, but only the PC has the Orin's key.

**How it was checked.** The same two faults were planted again, with a second net behind the guard. The tests with the
first fault asked for the tracker's state and the one with the second for the restart. Both were refused, nothing
reached the second net, and the Orin's log shows no restart. The guard itself was broken in 24 ways, and its 22 tests
noticed each one.

**The lesson:** before breaking a check on purpose, ask what it protects. If that is something live, cut the way to it
first.

## Sessions without a car (2026-12-27)

The restarts of that afternoon (the section above) left two sessions in which nobody but a few walkers and a dog passed:
`session_20261227_133410` (45 seconds) and `session_20261227_133457` (five minutes). Both were pulled whole. The panel
got two things wrong about them.

**"Missed 8 % of frames" was a false alarm.** The first one missed 31 of 372 frames, and the panel warns from 3 %. But
every start costs some: the camera already sends frames while the tracker loads its model. The ten sessions that counted
them missed 30 to 59 each, whether they lasted 45 seconds or 13 hours, all with the clocks locked. So the panel now warns
only when more than 100 frames were missed as well. A session with free clocks passes that within about three minutes.

**An enrich failed at its first step.** `alpr-run` and the classifiers took a session without a single
`vehicle_*_main_*.jpg` for a mistake, so the people step was never reached. A reinfer goes through all sessions, newest
first, and would have stopped there with 77 sessions still to do.

Such a session now ends with empty results. That mustn't hide a session whose pictures were never pulled or are gone,
because its good results would be replaced by nothing. The records tell the two apart: each one lists its 4K snaps
(`main_snaps`). `snap_assets.took_no_vehicle_snaps` is true only when the records can be read and none of a vehicle lists
any. Otherwise the commands refuse as before, and the saved results stay. In all 78 sessions on the disk, the records name
vehicle snaps exactly where there are such pictures; only the two short ones have neither.

**How it was checked.** The panel's own runner took copies of both sessions, and a made-up one in which nothing passed,
through enrich, reinfer, platecheck and relabel. With the old code, every enrich and the reinfer stopped at the first
step. The showcase lists the same cars before and after. On 150 pictures of an ordinary session, the old and the new code
gave the same plates and the same predictions. The tests noticed each of 23 planted faults.

## Types for the session files' records (2026-12-27)

A session's files are JSON, and the code passed their records around as plain dictionaries of anything (`dict[str,
Any]`, 305 times). A misspelt field name was found only by running the code, and often not even then:
`row.get("ocr_txet")` gives nothing, just like a field that an older session lacks. Item 13 of the December review.

**What there is now.** `common/records.py` names the fields of the records of every session file that the code reads. It
was written from the code and from all 78 sessions on the disk. A field that some files lack is marked as one that can
be absent. The code names the type where it reads a file. 182 uses of `dict[str, Any]` are left, nearly all for things
that aren't session records: pages, reports, counters, corpus rows. `_vehicles.json`, `_hourly.json` and
`_stationary_vehicles.json` have no type, because no code reads their fields. The types do nothing when the code runs.

**mypy alone wasn't enough.** It refuses a wrong name in `row["x"]` but lets `row.get("x")` through, which is how most
fields are read. `scripts/mypy_record_keys.py`, a plugin of some 20 lines, closes that (it is
`scripts/mypy_session_files.py` since the change below). It can't close three gaps: `"x"
in row`, a name known only at run time, and `.get` on a type variable. It uses mypy's internals, so a new mypy can break
it; `tests/test_common/test_records.py` then fails.

**The types can't drift from the files.** The tests that run a command for real check what it wrote against the types,
and those of the track, meta and people records are compared with their dataclasses.

**How it was checked.** All 1,121 files of the 78 sessions fit the types exactly. The old and the new code gave the same
results for the enrich commands, a corpus build and a head-to-head, the showcase on all sessions, the panel's pages, the
recovery of 20 sessions, the hourly counts of all 303,957 records, and the audit pools and plate anchors of every
session. A live session replayed on recorded traffic differed only by timing: another picture was dropped while both
camera slots were busy. One misspelt name was planted in each of 30 files, eight times over. mypy reported 213 of the
240, and the rest showed three places in `recover.py`, `hourly.py` and `session_infer.py` where session records were
still read untyped. Those are fixed. The others weren't names in a typed record: counters, settings, corpus rows, or a
file whose shape the code was still checking.

## Session files whose paths know their type (2026-12-27)

A review of items 12 and 13, made once both were live, had eight findings and a few small ones. This settles them all.

**A type could be left out.** `read_json` can return anything, so each reader had to name the type of what it read. It
could forget to, or name the wrong one. `_people.json`, `_static_plates.json` and the infrared log were written without
any. Now the path carries the type: `SessionFiles(d).alpr` is a `JsonFile[list[PlateReadRow]]`, a path like any other
that also reads and writes its own file (a log is a `JsonLines`). mypy refuses to write anything else to it, and its
plugin, renamed `scripts/mypy_session_files.py`, refuses the plain functions on such a path.

**mypy lets `row["x"]` pass when older sessions lack `x`**, and gives a plugin no way to step in. `basedpyright` has a
rule for exactly this, so CI runs it for that one rule. It found 20 such places at first. It is a development tool: the
Orin doesn't get it.

**Some files were never checked against their types.** Now the test of every command that writes a session file does so.

**The tests hardly looked at the top of `/stats`.** Of nine wrong numbers planted there (the days, the dates, the
busiest hour, the mean speed and so on) they noticed one, and six lines that merge the sessions' tallies could go wrong
unseen. Now two sessions are worked out by hand, and the tests notice all 41 planted faults.

**Some code was more general than its use.** `session_infer.py` has one type variable in place of three, and no casts.
The plate rollup allowed for several plate readers, but there is only one, and all 550,462 saved reads are its own.
`makemodel-compare` passed its settings on in an untyped dictionary. Now it names each one, and the two functions that
choose the cars have no defaults of their own that could hide a forgotten one.

**One comment was wrong.** The weekday share that helps to tell staff from visitors is of all a car's passes. The comment
and the name in `/api/cars` said it was of the arrivals. Counting only those would be worse: 15 of 4,700 cars would
change, 11 of them from visitor to staff on one to five arrivals. So the count stays as it was, and `/api/cars` now calls
it `weekday_frac`.

**How it was checked.** All 78 sessions on the disk fit the types. The old and the new code gave the same results for
the enrich commands on nine sessions, a corpus build and a head-to-head, 400 pulls from a stand-in device, the showcase
on all sessions (but for the renamed figure), the panel's pages, the snap planner on recorded and made-up tracks, and a
live session replayed on recorded traffic. One read had a probability of 0.9611 in one run and 0.961 in the other. It
lies on the edge between the two, and the same code gives both. Of 68 faults planted in the new code, the tests missed
26 at first. They now miss four: one that mypy refuses, and three that change nothing.

## One search for the vehicles in each snap (2026-12-27)

An enrich searched every 4K snap for vehicles twice: `alpr-run` did it for itself and kept nothing, and `classify`
did it again. Item 14 of the December review, the last one.

**What there is now.** `alpr-run` takes the vehicles from `_vehicle_boxes.json`, the classifiers' file, and adds
those of every snap that isn't in it yet. In an enrich it does the one search. `classify` then finds every snap's
vehicles known, so it doesn't load the detector, doesn't open the third of the snaps that have no car to crop, and
never looks at a snap twice. Reading a session's plates again needs no search either. `alpr-run` says at the end how
many snaps it searched. Delete the file to have a session searched again.

**What it saves: 6 of every 25 minutes.** The 8,083 vehicle snaps of `session_20261221_162917`, timed as on 25
December (a copy of the session, the panel's priorities, every snap read from the disk):

| Step | 25 December | Now |
| --- | --- | --- |
| `alpr-run` | 12.9 min | 12.8 min |
| `classify` | 10.5 min | 4.3 min |
| the other steps (not timed again) | 1.1 min | 1.1 min |
| **the whole enrich** | **24.5 min** | **18.2 min** |

`alpr-run` reads 10.7 snaps a second (10.6 before) and `classify` 32.9 (13.1 before).

**What changes in the plate reads.** The two searches weren't quite the same. The shared boxes come from the snap as
it was taken, where `alpr-run` searched it with the parked car masked out. They include motorcycles, which `alpr-run`
left out, and they are kept to a tenth of a pixel. The plate detector still sees only the masked snap.

| | Before | After | Gained, lost |
| --- | --- | --- | --- |
| 1,987 random car tracks from 74 sessions: snaps with a sure read (UK-shaped, 0.80 or more), of 7,262 | 2,457 | 2,466 | +35 −26 |
| the same tracks: best read sure | 1,053 | 1,052 | +9 −10 |
| the same tracks: best read sure, and another snap agrees | 749 | 748 | +10 −11 |
| Three whole sessions, 18,863 snaps: tracks whose plate passes the gate | 441 | 446 | +12 −7 |
| All 1,766 motorcycle tracks with 4K snaps: best read sure | 69 | 64 | +2 −7 |

- **Cars: no gain and no loss.** The differences go both ways, as often as chance would have it. They come from plate
  crops that are a pixel or so apart: one pixel can take the reader's confidence from 0.90 to 0.67, or back.
- **Motorcycles: fewer wrong plates.** On a motorcycle's track, the nearest car used to be searched for the plate. Now
  the motorcycle is. A plate is found on 1,220 of their 5,720 snaps, where it was 849. The pictures of the nine
  tracks in the table show that each of those sure plates belonged to another vehicle.
- **The audit set** (E1.2; 399 tracks). The best read is the plate that the person read on 71 of 85 tracks, before and
  after. Five fewer are sure (315, now 310) and none more. The set was drawn from reads that the old way had made, so
  a shift can only take some away. The random tracks above don't have that slant.
- **Make, body type and colour.** Their crops come from the same boxes as before, so they change only where the plate
  read on a snap did: on 104 of the 18,863 snaps of the three whole sessions. Of their 5,223 tracks, one has another
  make now, four have another body type and one has another colour.

No saved result changes until a session is read again, and none has to be.

**How it was checked.** The boxes saved for a session were those of a fresh search on each of 10,080 snaps from 66
sessions, so it makes no difference whether `alpr-run` or a classifier did the search. For the random tracks, the
motorcycles and the audit set, the old and the new boxes went through the same plate detector and reader in one run,
so nothing but the boxes could cause a difference. `alpr-run` and `classify` themselves then went over the three whole
sessions, and their files were compared with the saved ones. One of the three was searched afresh: the boxes were the
same on all of its 8,083 snaps. Every snap with the same crop as before got the same three answers. The tests noticed
all 22 faults planted in the new code.

**A gap closed on the way.** The vehicles found in a snap are saved under its name. So those found in a picture that a
broken pull left half empty would have outlived the next pull, which fetches the whole one, and now the plate reads
would have gone by them too. `read_image` therefore refuses every JPEG without its end marker, which is how `pull`
knows what to fetch again. Nothing on the PC is affected: its 550,462 vehicle snaps and 459,633 plate crops are whole,
but for the three empty files that the October power cut left.

**Not worth building.** On 8 % of all car tracks the only sure plate was that of a car parked or stopped in view. With
such plates left out, 8 of 330 of these tracks got a sure read of their own. The others' plates can't be read anyway,
so it would add a read to about 0.2 % of the cars.
