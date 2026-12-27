# Architecture artifact

`index.html` is the source of the **StreetTracker Architecture** page on claude.ai:
<https://claude.ai/artifact/KKtkUTiBnJhmNfNCxi86Ry>. **The page is public: anyone with the link can
open it.** It covers the hardware, the live Orin pipeline, offline enrichment, the training loop,
storage and the four web apps. Every component has a plate-style discussion ID (`HW-1`, `RT-6`,
`EN-5` …), and `#<id>` links (e.g. `#rt-snap`) open its pop-up.

The page describes the system as of **2026-10-26** (PRs up to #140), and its figures are from
**2026-10-05** (data 2026-05-24 → 2026-10-04). The components named after "Updated since" at its top
are newer. When a component changes, update it and that list.

| Published | What changed |
| --- | --- |
| version 4, 2026-11-14 | `EN-8`: the stationary-vehicle guard (PR #156) |
| version 5, 2026-11-15 | `EN-8`, `WEB-3`: the guard playbook (PR #160) |
| version 6, 2026-12-07 | `EN-6`, `EXT-1`: the MOT history API returns new cars too, and its 404s are mostly misreads (PR #166). The page's `claude:search` meta tag |
| version 7, 2026-12-26 | `HW-2`, `WEB-3`: the clock lock. `EN`, `EN-8`: the one-pass `classify`. `RT-1`, `ST-2`: the frame queue and the frame times. `RT-3`: the tracker's settings. `RT-5`: the count that numbers the stills. `ST-4` and the software table: the old tools that were removed |
| version 8, 2026-12-26 | the lines that still spoke of October as now: the top of the page, `HW-3`, `RT-1`, `RT-2`, `WEB-4`, the metrics and the test count in the software table |
| version 9, 2026-12-26 | `WEB-2`: the gallery draws its cards as it is scrolled, and a refresh reads only the sessions that changed (PR #187). The code version at the top |
| version 10, 2026-12-27 | `RT-5`, `RT-7`, `RT-8`: only a track in view asks for stills, and it closes once its last one has landed (PR #189). `HW-4`: the repo creates the PC's two scheduled tasks (PR #190). `HW-2` and the top of the page: the code version |
| version 11, 2026-12-27 | The software table: aiohttp 3.14.5 (PR #192). `HW-2` and the top of the page: the code version |
| version 12, not published yet | `EN`, `EN-2`, `EN-8`, the list of files and the metrics: each still is searched for vehicles once, and an enrich is shorter. `EN-10`, `WEB-2`: files that have moved (PR #194) |

## Files

| Path | What |
| --- | --- |
| `index.html` | Artifact source. No `<!doctype>`/`<head>`: `.claude/arch_check.py` adds them. |
| `assets/site_*.webp` | Redacted screenshots of the showcase, control panel and Orin dashboard (`*_th` = card thumbnails). `site_training.webp` is the July capture from `docs/assets/`. |
| `assets/scene_overlay.jpg`, `track_snaps.jpg`, `sample_hq.jpg`, `plate_masked.png` | Pipeline samples from track 2676 of `session_20261001_190826`. |
| `assets/hw_*.jpg` | Hardware photos (credits below). |

## Republish

From Claude Code, run `.claude/arch_check.py`, then publish the file it writes,
`.claude/arch_work/page/index.html`, as the `index.html` of the existing page, with any file of
`assets/` that changed. Before you change the source, make sure that nobody has edited the
published page: run the check on the source as it is, and compare the `sha256` of the file it
writes with the one `list_files` gives for the page. If they differ, read the published page and
keep what was changed there.

- **Nothing goes on the page that couldn't go into this public repo.** Only the operator can change
  who can open it, from the page's share menu. Check it (`read` in `get_artifact`) before publishing.
- **A text-only change needs only the page.** Files left out of `files` stay as published, so
  leave the images untouched. For a few lines, `edit_version` can change them on the published
  page itself; the page must then have the `sha256` of the file that the check wrote.
- **Publish the file the check writes, not the source.** The tool serves a file as it is, and the
  source lacks the outer shell (`<!doctype html>`, `<head>` …) that the published page has.
- **Run `.claude/arch_check.py` first, every time.** The component texts are single-quoted
  JavaScript strings, so an apostrophe must be written `\'`. One bare apostrophe stops the whole
  script, and the page then shows no cards, map chips or pop-ups. The check must end with
  `errors: 0` and its three pop-ups open. (A bare apostrophe in `EN-8` was merged in PR #156 and
  caught only by diffing against the published page.)

## Refresh the screenshots and samples

Scripts live in `.claude/` and write raw captures to `.claude/arch_work/` (gitignored, because
raw captures still show plates):

1. `uv run --no-sync python .claude/arch_capture.py [page ...]`: headless Edge captures with
   plate strings and operator tags covered by yellow bars. The plate and tag lists are built in
   memory from the showcase API and `output/showcase_metadata.json`, and never written to disk.
   Capture the control dashboard once only: each load fires a pull-estimate SSH call.
2. `uv run --no-sync python .claude/arch_redact.py [page ...]`: pixelates plates inside photos
   (detector union at several scales) and exports WebP files into `assets/`.
3. **Look at every redacted image at full resolution** and put boxes for missed plates in
   `.claude/arch_work/manual_boxes.json` (CSS px per page), then re-run step 2. The detector
   misses motion-blurred and oblique front plates; the 2026-10-05 capture needed 12 manual boxes.
4. `uv run --no-sync python .claude/arch_samples.py`: regenerates the pipeline samples.
5. `uv run --no-sync python .claude/arch_check.py`: checks widths, themes, overflow, console
   errors and pop-ups before republishing.

## Credits

- RLC-1224A product photos © Reolink.
- Jetson Orin Nano Developer Kit photos © NVIDIA.
- Alienware Aurora R13 photo © Dell.
- M.2 NVMe drive by User5515, CC0, via Wikimedia Commons (representative; the Orin's drive is a
  Lexar 1 TB).
