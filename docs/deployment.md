# Deploying and recovering

Procedures for a wiped or new Orin, what to back up, how to rebuild the dev box, and the
JetPack 7 plan. The day-to-day deploy rules (the schema-additive order, config backups) stay
in [`CLAUDE.md`](../CLAUDE.md#deploying-to-the-orin).

Moved from `CLAUDE.md` on 2026-11-11 with the text unchanged.

## Fresh deployment procedure

Canonical reference for any redeploy on a wiped Orin (new chassis, SD
swap, or JetPack upgrade — see [JetPack 7 upgrade plan](#jetpack-7-upgrade-plan)
for JP7 deltas).

### Backups to keep off-device

Three things are not in the repo and not portable from a fresh OS:

| File                                         | Why                                                                                            |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `~/streettracker/configs/camera.json`        | Reolink credentials + operator-traced road polygon + per-install snap_gate tuning. Gitignored. |
| `/etc/sudoers.d/streettracker-svc`           | Lets the `streettracker` user run `systemctl * streettracker.service` without password prompt. |
| `~/.ssh/authorized_keys` for `streettracker` | SSH keys for admin.                                                                            |

The TRT engine (`yolov8m.engine`) is deliberately _not_ on this list —
it's GPU-architecture-bound and must be rebuilt on the target device.

### Dev-box disaster recovery

The table above is **Orin-side only**. The dev box (this analysis
machine) holds a separate, mostly-irreplaceable set. As of 2026-07-09
the durable, non-sensitive pieces are pushed so a fresh `git clone`
recovers them (the repo is **public**, so secrets and plate/person
imagery are deliberately kept out):

| Artifact                                                                                                                                                                          | Where it now lives                                                   | Recreate cost if lost                                                                    |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| Operator-traced **scene geometry** (`.claude/{ghost_mask,snap_gate,triggers_proposal,road_polygon_user,road_zones,road_polygon,reolink_isp_current}.json` + `sketch_me_done.png`) | **In repo** (gitignore negations)                                    | Irreplaceable without the physical camera + operator re-sketch + weeks of band re-tuning |
| **Analysis / measurement scripts** (`.claude/*.py` — verdict/band/eval/bakeoff/coverage)                                                                                          | **In repo**                                                          | Re-derive methodology from scratch                                                       |
| **Small inference models** (`bodytype_b0.pt` and `colour_b0.pt`, 16 MB each) + all `*.meta.json` sidecars                                                                         | **In repo**                                                          | 12 h train / hard to reacquire                                                           |
| **Production make model** `makemodel_b0.pt` (164 MB, B6)                                                                                                                          | **GitHub Release `models-2026-10-26`** holds production `uk_make_0929_b6` (SHA-256 `f660a9eb…`); `models-2026-07-09` holds the older 0707 B6. Promotions from 2026-10-26 on publish `makemodel-<run>` automatically | ~1.5 days train on a months-built corpus                                                 |

Still **NOT** in GitHub — keep a private/external backup (too big, or
PII, or secret):

- **Training corpora** `runs/uk_crops_0924_576` (make — the plate-anchored
  corpus the production model trained on; also carries body-type + colour
  labels) + the legacy `runs/uk_crops_0707_576` / `runs/uk_crops_0708_bt_384`
  — the distilled datasets; source Orin sessions prune at 7 d, so these
  can't be re-mined once the box dies.
- **Per-session derived JSON** `output/*_{data,alpr,dvsa_labels,vehicles,makemodel,bodytype,people}.json`
  — all the ANPR/DVSA/people labels (plate PII); tar the non-image files.
- **The E1.2 audit set** `.claude/audit_e12/` (`manifest.json`, `labels.json`, `img/`) —
  hand-checked plate reads, about three operator-hours of labelling, kept frozen as the
  regression set for every later plate-pipeline change (plate PII).
- **Secrets**: `configs/dvsa.json` (DVSA API key), any `camera.json`
  (Reolink pw) — encrypted store / password manager, never the public repo.
- **Camera-ISP helpers** `.claude/setexp*.py` — re-ignored (hardcode the
  LAN IP + admin account); recover from the private backup.

The `output/` 4K images and `.claude/v*_main_*.jpg` debug snaps are
disposable (raw imagery, plate/person PII) — external backup only if the
imagery itself matters, not for tooling recovery.

### Rebuilding the PC, step by step

For a new disk, or another PC with Windows 11 and an NVIDIA card.

1. Install the graphics driver, Git and [uv](https://docs.astral.sh/uv/).
2. Clone the repo to a folder that stays, such as `D:\Projects\StreetTracker`. The other steps run in
   that folder. uv fetches Python 3.10 itself if there is none:

   ```powershell
   uv sync --extra alpr --extra dev
   ```

3. Link `output` to the disk that holds the sessions. In the repo's folder it is a junction, not a
   folder. If the sessions are lost too, make an empty folder there first, and `streettracker pull`
   what the Orin still has:

   ```powershell
   New-Item -ItemType Junction -Path output -Target E:\StreetTracker\output
   ```

4. Put back what the private backup has: `alpr.json`, `door_zone.json`, `dvsa.json` and `showcase.json`
   in `configs\` (each has an `.example.json` beside it that shows its form), `.claude\audit_e12\` and
   the corpora in `runs\`. To reach the Orin, also the key `~\.ssh\streettracker` and the `Host orin`
   entry of `~\.ssh\config`.
5. Fetch the production make model, the one model that isn't in the repo. This is the release of
   2026-10-26; if there is a newer one, named `makemodel-<run>`, take that. The vehicle detector and the
   plate reader fetch their own weights when they are first used.

   ```powershell
   curl.exe -L -o src\streettracker\analysis\makemodel\models\makemodel_b0.pt https://github.com/nicholasaross/StreetTracker/releases/download/models-2026-10-26/makemodel_b0.pt
   ```

6. Have Windows start both sites at logon, and start them now. If Windows asks whether Python may use
   the network, allow private networks, so that other devices can see the panel.

   ```powershell
   uv run --no-sync streettracker autostart
   Start-ScheduledTask StreetTrackerShowcase; Start-ScheduledTask StreetTrackerControlPanel
   ```

7. Check that `uv run --no-sync pytest` passes, that <http://127.0.0.1:8090/> and <http://localhost:8095/>
   answer, and that the panel shows the Orin.

### One-time host setup

```bash
# As an admin user on the freshly-flashed Orin:
sudo useradd -m -s /bin/bash streettracker
sudo usermod -aG video,sudo,systemd-journal streettracker
# video for nvidia; systemd-journal so streettracker can read its own
# service logs (without this, `journalctl -u streettracker` looks
# empty rather than erroring).
sudo mkdir -p /home/streettracker/.ssh
sudo cp ~/.ssh/authorized_keys /home/streettracker/.ssh/
sudo chown -R streettracker:streettracker /home/streettracker/.ssh
sudo chmod 700 /home/streettracker/.ssh
sudo chmod 600 /home/streettracker/.ssh/authorized_keys

# Scoped NOPASSWD for service management.
echo "streettracker ALL=(ALL) NOPASSWD: /bin/systemctl * streettracker.service" \
  | sudo tee /etc/sudoers.d/streettracker-svc
sudo chmod 440 /etc/sudoers.d/streettracker-svc
```

### Repo + venv setup

```bash
ssh streettracker@orin
git clone https://github.com/nicholasaross/StreetTracker.git ~/streettracker
cd ~/streettracker
scripts/setup_orin.sh         # idempotent: apt deps + uv + uv sync +
                              # tensorrt symlinks + bashrc LD_LIBRARY_PATH
                              # + power mode + clock lock
```

Handles both JP6 (Ubuntu 22.04 / Py 3.10) and JP7 (Ubuntu 24.04 / Py
3.12) via uv's `.python-version` honouring.

**Recovery from a venv rebuild.** A `uv sync` that recreates `.venv`
(e.g. after a `.python-version` change) wipes the system-tensorrt
symlinks. The systemd service then fails with `ModuleNotFoundError: No
module named 'tensorrt'` and restart-loops. Recovery:

```bash
ssh streettracker@orin "cd ~/streettracker && scripts/setup_orin.sh --symlinks-only && sudo -n systemctl restart streettracker.service"
```

No sudo/apt/network needed — `--symlinks-only` runs the symlink step in
isolation. Hit this on 2026-05-25 during the 3.10 → 3.11 → 3.10 pin
churn, hence the dedicated flag.

### Updating single packages on the Orin

Install them by name, at the lock's versions, and never with a bare `uv sync`
([why](../CLAUDE.md#compatibility-rules)). As done for aiohttp and four others on 2026-12-27:

1. On the PC, move the lock on and merge it. `uv export --frozen --no-emit-project --all-extras` then lists every
   package with its checksums. Copy the blocks of the packages to install into a file, `packages.txt`, and copy that
   to the Orin.
2. On the Orin, keep a list of what is installed, for the way back:
   `uv pip freeze --python .venv/bin/python > ~/packages_before.txt`.
3. Try the new versions beside the running tracker, from a folder of their own:
   `uv pip install --target ~/trial --python .venv/bin/python --no-deps --require-hashes -r packages.txt`. With
   `PYTHONPATH=~/trial`, load the tracker and run what uses the packages. For aiohttp that is a picture from the camera
   (`device/snapshotter.py`) and the page (`device/dashboard.py`).
4. `git pull`, then `uv pip install --python .venv/bin/python --no-deps --require-hashes -r packages.txt`, first with
   `--dry-run`. `uv pip check --python .venv/bin/python` says whether everything still fits together. The running
   tracker keeps its old files open and isn't disturbed.
5. Roll from the panel. The page then names the aiohttp in use: `curl -sI http://orin:8080/`.

To go back, install the versions in `~/packages_before.txt` by name in the same way, and restart.

### Per-deploy files

```bash
scp <backup>/camera.json streettracker@orin:~/streettracker/configs/

cd ~/streettracker
uv run streettracker export-engine yolov8m.pt
# ~5 min on Orin Nano Super. The output filename must match
# `inference.engine_path` in camera.json — the load-time validator
# catches mismatches with a clear JSON-path error.
```

**A `camera.json` saved before 2026-12-26 needs an edit first.** Code from that date on refuses six
keys under `snapshot` and names them in its error: `max_snaps_per_track`, `refire_growth_factor`,
`decay_ratio`, `plateau_frames`, `max_wait_frames` and `exit_margin_frac`. Take out the ones the file
has. The Orin's own file held the first two, at their default values. They were removed on 2026-12-26
(backup `camera.json.bak.20261226T180607Z`), so its file suits the code from before that date and
after it.

### Systemd install + smoke

```bash
sudo cp scripts/systemd/streettracker.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo -n systemctl enable --now streettracker.service
journalctl -u streettracker -f                  # Ctrl-C once frames flow
curl http://orin:8080/                          # "no sessions yet" page
                                                # or latest summary redirect
```

Roll back: `sudo -n systemctl disable --now streettracker.service`. SD
card unchanged; next `enable --now` starts a fresh session.

### Clock lock

The Jetson lowers its CPU, GPU and memory clocks when it isn't busy, and with
them free the tracker is slower than the camera. `jetson_clocks` locks them at
the top of the power mode's range, but only until the next reboot or change of
power mode. `streettracker-clocks.service` runs it at every boot.

`setup_orin.sh` installs that service (step 6). On a device that is already set
up, run this from the Orin's admin account, because the `streettracker` account
may not install services:

```bash
sudo ~streettracker/streettracker/scripts/setup_orin.sh --clocks-only
```

It locks the clocks at once, without touching the running tracker, and prints
the GPU's clock. Run it again after changing the power mode with `nvpmodel`.

- **Check:** the panel's Orin card warns while the clocks are free, and each
  session's `_meta.json` records them (`device_clocks`) with the number of
  frames the tracker had no time for (`frames_dropped`).
- **Lock until the next reboot only:** `sudo jetson_clocks`. The live device
  lets the `streettracker` account run this one without a password.
- **Undo:** `sudo systemctl disable streettracker-clocks.service`, then reboot.

## JetPack 7 upgrade plan

NVIDIA's JP7 for Orin Nano has shipped as **JetPack 7.2** (Jetson Linux
39.2, CUDA 13.2.1, TensorRT 10.16.2, Ubuntu 24.04, Py 3.12 native;
verified 2026-06-07). Before flashing, five repo edits have to land or
the redeploy will fail at `uv sync` — and the hard prerequisite gating
all of it is **torch-wheel availability** (see the go/no-go gate below):

| What                     | Where                                               | JP6 today                                                      | JP7 target                                                                                                                                                          |
| ------------------------ | --------------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python pin               | `.python-version`                                   | `3.10`                                                         | `3.12`                                                                                                                                                              |
| Jetson torch wheel index | `pyproject.toml` `[[tool.uv.index]]`                | `https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/`             | `https://pypi.jetson-ai-lab.io/jp7/cu13x/+simple/` (CUDA 13.2 → `cu132`/`cu130`; **not published as of 2026-06-07** — gate-check via `scripts/check_jp7_wheel.ps1`) |
| cuDSS dep                | `pyproject.toml` `nvidia-cudss-cu12`                | `cu12`                                                         | `cu13` if JP7 ships CUDA 13.x (confirm)                                                                                                                             |
| CUDA lib path            | `scripts/setup_orin.sh` `CUDA_LIB=...`              | `/usr/local/cuda-12.6/lib64`                                   | auto-detect or hardcode `cuda-13.x`                                                                                                                                 |
| Systemd LD_LIBRARY_PATH  | `scripts/systemd/streettracker.service` Environment | `cuda-12.6/lib64` + `python3.10/site-packages/nvidia/cu12/lib` | both paths shift                                                                                                                                                    |

**Go/no-go gate.** JP7.2 is out, but **don't flash until the wheel gate
is green**: run `scripts/check_jp7_wheel.ps1` from the dev box (exit 0 =
a `jp7`/CUDA-13.x `cp312`+`aarch64` torch **and** torchvision wheel is
published on jetson-ai-lab — the only `sm_87`-safe source; the official
PyTorch SBSA `cu126` wheel has `sm_87` gaps → silent NaN). **NOT YET as
of 2026-06-07** (`jp7/` 404s); stay on JP6 meanwhile — the live service
is safe (`--no-sync` blocks resync against the decaying JP6 index).

**When the gate is green.** Spin up `claude/jp7-readiness`, make the five
edits, then flash and run the [Fresh deployment
procedure](#fresh-deployment-procedure). **Caveat — there is only ONE
Orin, no separate test box** (the earlier "verify on a test Orin" plan is
infeasible): flash JP7.2 onto a _second_ NVMe and keep the current JP6
drive physically intact as the rollback + `output/` backstop; a
major-version flash also rewrites the module QSPI bootloader, so
reverting = re-flash QSPI to JP6 + reinsert the old drive (downtime, not
a swap). PR #15 hardening (forgiving stream-name lookup + engine-path
validation) means small config drift won't block the redeploy.
