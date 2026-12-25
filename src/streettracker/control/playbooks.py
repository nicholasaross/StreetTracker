"""Multi-step playbooks — the one-click operational workflows.

A **playbook** runs an ordered list of **steps** to completion, stopping on the
first failure (remaining steps are marked *skipped*). Each step is either:

* a **job** — a command run through the shared :class:`~streettracker.control.jobs.JobRunner`
  (so it inherits the lane model, the live progress/ETA, and the copy-paste
  Claude prompt on failure); or
* an **action** — an in-process coroutine returning a :class:`StepResult` (for
  steps that aren't a subprocess, e.g. an SSH service restart or a model file
  swap — used by the device/promote playbooks).

Playbooks run sequentially within themselves (each step is awaited before the
next), so the lane model only matters for *other* concurrent work.

Most playbooks are job chains; several end by refreshing the showcase:

* **enrich** — ``alpr-run`` → ``dvsa-label`` → ``dvsa-apply`` → ``vehicles`` →
  ``classify`` → ``people`` on one pulled session (the documented enrichment
  order).
* **build-train** — ``makemodel-build-uk`` → ``makemodel-train-uk`` →
  ``makemodel-compare`` (the head-to-head the promote recommendation reads).
* **reinfer** — ``makemodel`` on every session, then a showcase refresh.
* **rescore** — ``alpr-rescore`` → ``dvsa-label`` → ``dvsa-apply`` →
  ``vehicles`` on every session whose plate reads still carry the pre-2026-09-28
  confidence, then a showcase refresh.
* **relabel** — ``dvsa-label`` → ``dvsa-apply`` → ``vehicles`` on every
  re-scored session, then a showcase refresh: re-applies the plate gate after
  ``configs/alpr.json`` changes (rescore skips sessions it has already done).
* **guard** — ``makemodel`` → ``bodytype`` → ``colour``, each with
  ``--only-changed``, on every session whose classifier results predate the
  stationary-vehicle guard, then a showcase refresh.
* **platecheck** — ``alpr-colour`` on every session with plate reads, then
  ``dvsa-label`` → ``dvsa-apply`` → ``vehicles`` on each, then a showcase
  refresh: the plate-colour check plus the current plate gate.

Two start with an action, are destructive, and need the operator's confirmation:

* **roll** — restart the Orin's service, then ``pull`` the session that closed.
* **promote** — back up and replace the production make model, then publish it
  (``model-release``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp

from streettracker.common.fileio import atomic_write_json
from streettracker.common.recover import not_finalised_reason
from streettracker.control import history, introspect, orin, prompts
from streettracker.control.jobs import JobRunner, JobSpec

logger = logging.getLogger(__name__)

# Canonical enrichment args (see CLAUDE.md "Plate reading" / "Classifiers").
GHOST_MASK = ".claude/ghost_mask.json"


@dataclass
class StepResult:
    """Outcome of an in-process action step."""

    ok: bool
    message: str = ""


ActionFn = Callable[[], Awaitable[StepResult]]


@dataclass
class Step:
    """One playbook step: exactly one of ``job`` / ``action`` is set."""

    label: str
    job: JobSpec | None = None
    action: ActionFn | None = None


class Playbook:
    """A running (or finished) sequence of steps + its per-step state."""

    def __init__(
        self, name: str, steps: list[Step], label: str = "", target: str | None = None
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.label = label or name
        self.target = target  # what it works on, for the duplicate check (see submit)
        self.steps = steps
        self.status = "queued"  # queued | running | succeeded | failed | cancelled
        self.created_at = time.time()
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self.current = -1
        self.cancelled = False
        self.task: asyncio.Task[None] | None = None
        self.states: list[dict[str, Any]] = [
            {"label": s.label, "status": "pending", "job_id": None, "message": ""} for s in steps
        ]

    @property
    def elapsed_s(self) -> float | None:
        if self.started_at is None:
            return None
        end = self.ended_at if self.ended_at is not None else time.time()
        return end - self.started_at


class PlaybookBusy(Exception):
    """The same playbook is already queued or running, so a second is refused."""

    def __init__(self, existing: Playbook) -> None:
        super().__init__(
            f"'{existing.label}' is already running (playbook {existing.id}): "
            "wait for it to finish, or cancel it first"
        )
        self.existing = existing


def _action_prompt(pb: Playbook, step_label: str, message: str, *, cancelled: bool = False) -> str:
    """A copy-paste Claude prompt for a failed/cancelled in-process *action* step.

    Job steps get their prompt from the job runner; action steps (SSH restart,
    model swap, showcase refresh) have no subprocess, so build the same kind of
    self-contained prompt from the playbook name, the step, and its message."""
    lines = [message] if message else []
    report = prompts.JobReport(
        kind=pb.name,
        command=f"playbook '{pb.name}' → action step '{step_label}'",
        cwd=str(Path.cwd()),
        status="cancelled" if cancelled else "failed",
        log_tail=lines,
        issue=prompts.summarize_issue(None, lines),
        summary=message,
    )
    return prompts.build_prompt(report)


class PlaybookRunner:
    """Submits + tracks playbooks, running each step's job on the shared
    :class:`JobRunner` so the UI shows live per-step progress and prompts."""

    def __init__(self, jobs: JobRunner, history_path: Path | None = None) -> None:
        self.jobs = jobs
        self.history_path = history_path
        self._history = history.load(history_path)  # terminal snapshots from prior runs
        self.playbooks: dict[str, Playbook] = {}
        self._order: list[str] = []

    def snapshots(self, limit: int = 50) -> list[dict[str, Any]]:
        """Persisted (prior-run) snapshots + live playbooks, most recent ``limit``.

        Prior-run history older than ``history.MAX_AGE_S`` (60h) is dropped so the
        panel list stays bounded even across a long-running panel (the on-disk file
        is pruned on append)."""
        combined = [*history.prune_old(self._history), *(self.snapshot(pb) for pb in self.list())]
        return combined[-limit:]

    def active(self, name: str, target: str | None = None) -> Playbook | None:
        """The queued or running playbook with this name and target, if any."""
        for pb in self.playbooks.values():
            if pb.name == name and pb.target == target and pb.status in ("queued", "running"):
                return pb
        return None

    def submit(
        self, name: str, steps: list[Step], label: str = "", target: str | None = None
    ) -> Playbook:
        """Start a playbook, or raise :class:`PlaybookBusy` if it would repeat one.

        Two playbooks are the same when they share a name and a ``target``: the
        session, for enrich, which may run on several sessions in turn; ``None``
        for every other playbook, so only one of each runs at a time. The check
        and the registration have no ``await`` between them, so two requests
        that arrive together can't both pass it (on 2026-11-28 two enrich
        requests 36 ms apart ran the whole playbook twice on one session).
        """
        existing = self.active(name, target)
        if existing is not None:
            raise PlaybookBusy(existing)
        pb = Playbook(name, steps, label, target)
        self.playbooks[pb.id] = pb
        self._order.append(pb.id)
        pb.task = asyncio.create_task(self._run(pb))
        return pb

    def get(self, pid: str) -> Playbook | None:
        return self.playbooks.get(pid)

    def list(self) -> list[Playbook]:
        return [self.playbooks[i] for i in self._order]

    async def wait(self, pid: str) -> None:
        pb = self.playbooks.get(pid)
        if pb is not None and pb.task is not None:
            await pb.task

    async def cancel(self, pid: str) -> bool:
        pb = self.playbooks.get(pid)
        if pb is None:
            return False
        pb.cancelled = True
        # Propagate to the step currently in flight, if it's a job.
        if 0 <= pb.current < len(pb.states):
            jid = pb.states[pb.current]["job_id"]
            if jid:
                await self.jobs.cancel(jid)
        return True

    def snapshot(self, pb: Playbook) -> dict[str, Any]:
        steps = []
        for st in pb.states:
            entry: dict[str, Any] = {
                "label": st["label"],
                "status": st["status"],
                "message": st["message"],
            }
            if st.get("prompt"):
                entry["prompt"] = st["prompt"]
            if st["job_id"]:
                job = self.jobs.get(st["job_id"])
                entry["job"] = job.snapshot() if job is not None else None
            steps.append(entry)
        return {
            "id": pb.id,
            "name": pb.name,
            "label": pb.label,
            "status": pb.status,
            "created_at": pb.created_at,
            "started_at": pb.started_at,
            "ended_at": pb.ended_at,
            "elapsed_s": pb.elapsed_s,
            "current": pb.current,
            "steps": steps,
        }

    async def _run(self, pb: Playbook) -> None:
        pb.status = "running"
        pb.started_at = time.time()
        # Hold the machine awake for the WHOLE playbook, not just while each
        # step's job runs: the gaps between steps (and action steps) are where
        # an idle box used to fall asleep mid-reinfer.
        self.jobs.acquire_wake()
        try:
            for i, step in enumerate(pb.steps):
                if pb.cancelled:
                    pb.status = "cancelled"
                    break
                pb.current = i
                pb.states[i]["status"] = "running"
                ok, status = await self._run_step(pb, i, step)
                pb.states[i]["status"] = status
                if not ok:
                    pb.status = "cancelled" if status == "cancelled" else "failed"
                    break
            else:
                pb.status = "succeeded"
            # Steps that never ran become "skipped".
            for st in pb.states:
                if st["status"] == "pending":
                    st["status"] = "skipped"
        except Exception:
            pb.status = "failed"
            logger.exception("[control] playbook %s crashed", pb.id)
        finally:
            self.jobs.release_wake()
            pb.ended_at = time.time()
            if pb.status == "running":  # safety net
                pb.status = "failed"
            if self.history_path is not None:
                with contextlib.suppress(Exception):
                    history.append(self.history_path, self.snapshot(pb))

    async def _run_step(self, pb: Playbook, i: int, step: Step) -> tuple[bool, str]:
        if step.job is not None:
            job = self.jobs.submit(step.job)
            pb.states[i]["job_id"] = job.id
            await self.jobs.wait(job.id)
            return (job.status == "succeeded", job.status)
        if step.action is not None:
            try:
                res = await step.action()
            except Exception as exc:
                msg = f"action error: {exc}"
                pb.states[i]["message"] = msg
                pb.states[i]["prompt"] = _action_prompt(pb, step.label, msg)
                logger.exception("[control] playbook %s step %d action crashed", pb.id, i)
                return (False, "failed")
            pb.states[i]["message"] = res.message
            if not res.ok:
                pb.states[i]["prompt"] = _action_prompt(pb, step.label, res.message)
            return (res.ok, "succeeded" if res.ok else "failed")
        msg = "step has neither a job nor an action"
        pb.states[i]["message"] = msg
        pb.states[i]["prompt"] = _action_prompt(pb, step.label, msg)
        return (False, "failed")


# ----------------------------------------------------------------------
# Playbook factories + the name registry the server dispatches on
# ----------------------------------------------------------------------


def enrich_steps(session_dir: str) -> list[Step]:
    """The documented per-session enrichment chain."""
    return [
        Step(
            "ALPR plate OCR",
            job=JobSpec(
                "alpr-run",
                [session_dir, "--pipeline", "preferred", "--pre-crop", "--ghost-mask", GHOST_MASK],
            ),
        ),
        Step("DVSA make/model lookup", job=JobSpec("dvsa-label", [session_dir])),
        Step("Apply DVSA labels", job=JobSpec("dvsa-apply", [session_dir])),
        Step("Per-vehicle aggregation", job=JobSpec("vehicles", [session_dir])),
        Step("Make, body type and colour", job=JobSpec("classify", [session_dir])),
        Step("People enrichment", job=JobSpec("people", [session_dir])),
    ]


def build_train_steps(
    corpus_dir: str,
    out_dir: str,
    *,
    # Defaults reproduce the PRODUCTION recipe: B6@528 on 576px crops (the
    # promoted uk_make_0707_b6 run, make@1 0.451). Bumped from B5@456/512
    # on 2026-07-15 -- the playbook had gone stale against the B6 promotion.
    output_size: str = "576",
    # Must be a canonical arch name -- the makemodel-train-uk CLI's --backbone
    # validates against SUPPORTED_ARCHS (efficientnet_b0/b4/b5/b6/b7), not the
    # "b6" shorthand used in docs.
    backbone: str = "efficientnet_b6",
    input_size: str = "528",
    # 20, not 30: CosineAnnealingLR's T_max follows --epochs, and the late-LR
    # lift is where the last ~1pp comes from (0707 run: 0.442->0.451 over
    # epochs 15-20). At --epochs 30 the anneal is too slow for --patience 5 --
    # the 0715 run early-stopped at epoch 18 (0.433) before its tail arrived.
    epochs: str = "20",
    # The CLI default batch (64) OOMs big backbones on the dev-box 3080
    # (10 GB). 6, not 8: measured 2026-09-29, B6@528 at batch 8 reserves
    # 9.49 GiB, which can't fit beside the Windows desktop (~0.7 GiB for
    # dwm alone), so WDDM pages 834 MiB to system RAM and training runs at
    # 3.4 img/s; batch 6 reserves 7.46 GiB, doesn't spill, and runs at
    # 18.2 img/s (5.4x faster). The 0924 run's ~200 min epochs were this
    # spill. Lower for a smaller card.
    batch_size: str = "6",
    # The control panel (and thus build-train) runs on the Windows dev box,
    # where a multi-worker DataLoader stalls -- workers and GPU sit idle, no
    # epoch completes. num_workers=0 (synchronous, single-process loading) is
    # reliable; the per-epoch cost is acceptable since crops cache in RAM.
    num_workers: str = "0",
    output_root: str | None = None,
    # Keep at most this many crops per car (its largest), so a few resident
    # cars with hundreds of snaps don't dominate what the model sees; None
    # keeps every crop.
    max_per_car: int | None = None,
) -> list[Step]:
    """Rebuild the UK crop corpus, train the make classifier on it, then run
    the head-to-head against production (``makemodel-compare``) -- the
    candidate's val make@1 isn't comparable with production's once the crop
    mode differs, so the promote recommendation needs the report."""
    build_args = [corpus_dir, "--output-size", output_size]
    if max_per_car is not None:
        build_args += ["--max-per-car", str(max_per_car)]
    compare_args = [
        corpus_dir,
        "--candidate",
        str(Path(out_dir) / "best.pt"),
        "--runs-dir",
        str(Path(out_dir).parent),
    ]
    if output_root is not None:
        compare_args += ["--output-root", output_root]
    return [
        Step(
            "Build UK crop corpus",
            job=JobSpec("makemodel-build-uk", build_args),
        ),
        Step(
            "Train UK make classifier",
            job=JobSpec(
                "makemodel-train-uk",
                [
                    corpus_dir,
                    "--out",
                    out_dir,
                    "--backbone",
                    backbone,
                    "--input-size",
                    input_size,
                    "--epochs",
                    epochs,
                    "--batch-size",
                    batch_size,
                    "--num-workers",
                    num_workers,
                ],
            ),
        ),
        Step(
            "Head-to-head vs production",
            job=JobSpec("makemodel-compare", compare_args),
        ),
    ]


@dataclass
class PlaybookContext:
    """Config the action playbooks need: where data lives + how to reach the
    device. Built by the server from its run config + state."""

    output_root: Path
    runs_dir: Path
    model_path: Path
    orin_host: str = orin.DEFAULT_HOST
    orin_user: str = orin.DEFAULT_USER
    orin_key: str = orin.DEFAULT_KEY
    remote_parent: str = orin.DEFAULT_REMOTE_PARENT
    target: str = "output"
    showcase_url: str = "http://127.0.0.1:8090"


def _do_roll(old_session: str, ctx: PlaybookContext) -> StepResult:
    """Restart the device service (finalising ``old_session`` + starting a new
    one) and report the handover. Blocking — call via ``asyncio.to_thread``."""
    ok, detail = orin.restart_service(ctx.orin_host, ctx.orin_user, ctx.orin_key)
    if not ok:
        return StepResult(False, f"service restart failed: {detail}")
    time.sleep(4.0)  # let the unit come back up and create the next session
    snap = orin.orin_live_snapshot(ctx.orin_host, ctx.orin_user, ctx.orin_key, ctx.remote_parent)
    if not snap.reachable:
        return StepResult(False, "device unreachable after restart")
    if snap.service_active != "active":
        return StepResult(False, f"service not active after restart ({snap.service_active})")
    if snap.live_session == old_session:
        return StepResult(
            False, f"a new session was not created (still {old_session}); not pulling"
        )
    n = orin.count_finalized_tracks(
        ctx.orin_host, ctx.orin_user, ctx.orin_key, ctx.remote_parent, old_session
    )
    finalised = f"{n} tracks finalised" if n is not None else "track count unavailable"
    return StepResult(
        True, f"finalised {old_session} ({finalised}); now recording {snap.live_session}"
    )


def roll_and_pull_steps(old_session: str, ctx: PlaybookContext) -> list[Step]:
    """Restart the device (close ``old_session``, open a new one), then pull
    ``old_session`` to the dev box."""

    async def roll() -> StepResult:
        return await asyncio.to_thread(_do_roll, old_session, ctx)

    pull_args = [
        "--session",
        old_session,
        "--host",
        ctx.orin_host,
        "--user",
        ctx.orin_user,
        "--key",
        ctx.orin_key,
        "--remote-parent",
        ctx.remote_parent,
        "--target",
        ctx.target,
        "--only-main",
        "--skip-existing",
    ]
    return [
        Step(f"Roll device — finalise {old_session}, start new session", action=roll),
        Step(f"Pull {old_session}", job=JobSpec("pull", pull_args)),
    ]


def promote_model(
    ctx: PlaybookContext,
    run_name: str | None = None,
    *,
    reader: Callable[[Path], introspect.ModelInfo | None] = introspect.model_info,
    now: datetime | None = None,
) -> StepResult:
    """Promote a training run's ``best.pt`` to the production model: back the
    current model up, copy the candidate in, and write the metadata sidecar +
    corpus fingerprint. Blocking (file IO) — call via ``asyncio.to_thread``."""
    runs = introspect.training_runs(ctx.runs_dir)
    if run_name:
        run = next((r for r in runs if r.name == run_name), None)
        if run is None:
            return StepResult(False, f"no training run named {run_name}")
    else:
        # One-click "promote best": only what the recommendation vouches for
        # (head-to-head win, or a same-crop val gain) -- never a model whose
        # score isn't comparable with production's. A named run stays the
        # operator's explicit, confirm-gated call.
        run, why = introspect.promote_candidate(reader(ctx.model_path), runs)
        if run is None:
            return StepResult(False, f"nothing to promote: {why}")
    cand = Path(run.path) / "best.pt"
    if not cand.is_file():
        return StepResult(False, f"{run.name} has no best.pt")
    meta = reader(cand)
    if meta is None:
        return StepResult(False, f"could not read candidate checkpoint {cand}")

    when = now or datetime.now()
    model_path = ctx.model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    backup_name = None
    if model_path.is_file():
        backup = model_path.parent / f"{model_path.stem}.{when.strftime('%Y%m%dT%H%M%S')}.pt"
        shutil.copy2(model_path, backup)
        backup_name = backup.name
    shutil.copy2(cand, model_path)

    corpus = _run_corpus(run, ctx.runs_dir)
    sidecar = {
        "arch": meta.arch,
        "input_size": meta.input_size,
        "n_makes": meta.n_makes,
        "val_make_top1": meta.val_make_top1,
        "promoted_at": when.strftime("%Y-%m-%d"),
        "source_run": run.name,
        # How its training crops were made: inference follows the checkpoint
        # (vehicle_locator.resolve_crop_settings); the panel uses this to tell
        # comparable runs from incomparable ones.
        "crop_mode": run.crop_mode,
        "crop_pad_frac": run.crop_pad_frac,
        "head_to_head": run.compare,
        "trained_corpus": (
            {
                "name": corpus.name,
                "n_cars": corpus.n_cars,
                "n_makes": corpus.n_makes,
                "n_crops": corpus.n_crops,
            }
            if corpus is not None
            else None
        ),
    }
    atomic_write_json(introspect.model_sidecar_path(model_path), sidecar)
    acc = f"{meta.val_make_top1:.3f}" if meta.val_make_top1 is not None else "?"
    msg = f"Promoted {run.name} (make@1 {acc}) -> {model_path.name}"
    if backup_name:
        msg += f"; backed up prior model to {backup_name}"
    return StepResult(True, msg)


def _run_corpus(run: introspect.TrainingRunInfo, runs_dir: Path) -> introspect.CorpusInfo | None:
    """The corpus ``run`` trained on (its history.json names it), else the
    newest corpus for runs from before the trainer recorded one. Recording
    the newest unconditionally wrote the wrong corpus on 2026-10-01: a
    capped corpus built after the promoted run's, whose crop count then made
    the retrain recommendation see 27k crops of phantom growth."""
    if run.corpus:
        recorded = Path(run.corpus.replace("\\", "/"))  # recorded on Windows
        for d in (recorded, runs_dir / recorded.name):
            info = introspect.corpus_info(d)
            if info is not None:
                return info
    return introspect.latest_corpus(runs_dir)


def promote_steps(ctx: PlaybookContext, run_name: str | None = None) -> list[Step]:
    """Swap the model in, then back it up as a GitHub Release.

    The make model is over GitHub's 100 MB file limit, so it can't be
    committed, and a Release is its only off-box copy. Promotion used to stop
    at the swap, and production ran a month ahead of its only backup (fixed
    by hand on 2026-10-26). If the release fails, the promote has already
    happened: re-run ``model-release`` alone (it is idempotent)."""

    async def act() -> StepResult:
        return await asyncio.to_thread(promote_model, ctx, run_name)

    return [
        Step("Promote model (backup + swap + sidecar)", action=act),
        Step(
            "Back up as a public GitHub Release",
            job=JobSpec("model-release", ["--model", str(ctx.model_path)]),
        ),
    ]


# /api/refresh rebuilds every session's vehicle aggregation, so it can take well
# over a minute on a large output root (~45s observed at ~4.5k cars). The old 30s
# cap timed out — and aiohttp's timeout raises an empty-str TimeoutError, which
# surfaced as the unhelpful "not reachable (  )".
SHOWCASE_REFRESH_TIMEOUT_S = 300


async def refresh_showcase(
    url: str, *, timeout_s: float = SHOWCASE_REFRESH_TIMEOUT_S
) -> StepResult:
    """POST ``/api/refresh`` so the showcase site re-aggregates new predictions."""
    target = url.rstrip("/") + "/api/refresh"
    try:
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as session,
            session.post(target) as resp,
        ):
            if resp.status != 200:
                return StepResult(False, f"showcase refresh returned HTTP {resp.status}")
            data = await resp.json()
            return StepResult(True, f"showcase refreshed ({data.get('cars', '?')} cars)")
    except asyncio.TimeoutError:
        return StepResult(
            False,
            f"showcase refresh timed out after {timeout_s:.0f}s at {url} — the re-aggregation "
            "may still be running; check the showcase, then re-run reinfer.",
        )
    except aiohttp.ClientError as exc:
        return StepResult(
            False,
            f"showcase not reachable at {url} ({exc!r}) — is `streettracker showcase` running "
            "on that port?",
        )
    except Exception as exc:  # never surface an empty "( )"
        return StepResult(False, f"showcase refresh failed at {url} ({type(exc).__name__}: {exc})")


def reinfer_steps(ctx: PlaybookContext) -> list[Step]:
    """Re-run the make/model classifier on every local session, then refresh the
    showcase so it reflects the new predictions. One GPU job per session
    (sequential), so this is a long, background-style playbook."""
    sessions = introspect.discover_session_dirs(ctx.output_root)
    steps: list[Step] = [
        Step(f"Make/model: {d.name}", job=JobSpec("makemodel", [str(d)])) for d in sessions
    ]

    async def refresh() -> StepResult:
        return await refresh_showcase(ctx.showcase_url)

    steps.append(Step("Refresh showcase", action=refresh))
    return steps


#: The classifier commands the stationary-vehicle guard shapes, in the
#: order ``classify`` takes them, with the step labels' names.
GUARDED_COMMANDS = {"makemodel": "Make/model", "bodytype": "Body type", "colour": "Colour"}


def sessions_needing_guard(output_root: Path) -> list[tuple[Path, list[str]]]:
    """Each session with classifier results made without the current
    stationary-vehicle guard, and the commands whose results they are: a
    ``_by_track.json`` not stamped with the guard's rule. A session with no
    such files has not been enriched, and enrich applies the guard."""
    from streettracker.analysis.stationary import guard_rule
    from streettracker.common.session_files import SessionFiles

    rule = guard_rule()
    out: list[tuple[Path, list[str]]] = []
    for d in introspect.discover_session_dirs(output_root):
        files = SessionFiles(d)
        paths = {
            "makemodel": files.makemodel_by_track,
            "bodytype": files.bodytype_by_track,
            "colour": files.colour_by_track,
        }
        commands = [
            tag
            for tag in GUARDED_COMMANDS
            if paths[tag].is_file() and introspect.guard_stamp(paths[tag]) != rule
        ]
        if commands:
            out.append((d, commands))
    return out


def guard_steps(ctx: PlaybookContext) -> list[Step]:
    """Apply the stationary-vehicle guard (review E2.6 f) to every session
    whose classifier results predate it, then refresh the showcase.

    Each command runs with ``--only-changed``: it keeps the saved rows whose
    crop the guard leaves alone and classifies only the rest (5 % of the
    snaps in ``output/`` on 2026-11-15, 1.8 % in the median session), so the
    whole output root takes a few hours where a full re-inference of the
    three heads would take about a day. A session drops out
    once its three per-track files carry the guard's stamp, so a stopped run
    picks up where it left off. Raises ``ValueError`` when nothing needs it.
    """
    sessions = sessions_needing_guard(ctx.output_root)
    if not sessions:
        raise ValueError(
            "nothing to patch: every session's classifier results already have the "
            "stationary-vehicle guard"
        )
    steps = [
        Step(
            f"{GUARDED_COMMANDS[tag]}, changed crops: {d.name}",
            job=JobSpec(tag, [str(d), "--only-changed"]),
        )
        for d, commands in sessions
        for tag in commands
    ]

    async def refresh() -> StepResult:
        return await refresh_showcase(ctx.showcase_url)

    steps.append(Step("Refresh showcase", action=refresh))
    return steps


def sessions_with_alpr(output_root: Path) -> list[Path]:
    """Finalised sessions with plate reads: what the playbooks that re-run
    ``vehicles`` over every session work through. A session pulled while the
    device still records it is left out, because ``vehicles`` can't run on it
    and a failed step skips every session after it."""
    return [
        d
        for d in introspect.discover_session_dirs(output_root)
        if (d / f"{d.name}_alpr.json").is_file() and not_finalised_reason(d) is None
    ]


def sessions_needing_rescore(output_root: Path) -> list[Path]:
    """Sessions with ALPR output whose read confidences predate the
    2026-09-28 fix (no ``ocr_conf`` stamp -- the old value was ~1.0 for
    every read, so the DVSA gate let misreads through)."""
    from streettracker.analysis.alpr.base import OCR_CONF_METHOD

    return [
        d
        for d in sessions_with_alpr(output_root)
        if introspect.alpr_stamp(d, "ocr_conf") != OCR_CONF_METHOD
    ]


def rescore_steps(ctx: PlaybookContext) -> list[Step]:
    """Fix the plate-read confidence on every affected session and carry it
    through to the labels: re-score from the saved plate crops (OCR only,
    no detection), re-run the DVSA harvest so reads that now fail the
    confidence gate stop labelling tracks, apply, re-aggregate, then
    refresh the showcase. Raises ``ValueError`` when nothing needs it."""
    sessions = sessions_needing_rescore(ctx.output_root)
    if not sessions:
        raise ValueError("nothing to re-score: every session already has the corrected confidence")
    steps: list[Step] = []
    for d in sessions:
        sd = str(d)
        steps += [
            Step(f"Re-score plate confidence: {d.name}", job=JobSpec("alpr-rescore", [sd])),
            Step(f"DVSA lookup: {d.name}", job=JobSpec("dvsa-label", [sd])),
            Step(f"Apply DVSA labels: {d.name}", job=JobSpec("dvsa-apply", [sd])),
            Step(f"Per-vehicle aggregation: {d.name}", job=JobSpec("vehicles", [sd])),
        ]

    async def refresh() -> StepResult:
        return await refresh_showcase(ctx.showcase_url)

    steps.append(Step("Refresh showcase", action=refresh))
    return steps


def sessions_rescored(output_root: Path) -> list[Path]:
    """Sessions whose plate reads carry the corrected confidence -- the
    only ones a plate-gate value means anything on."""
    from streettracker.analysis.alpr.base import OCR_CONF_METHOD

    return [
        d
        for d in sessions_with_alpr(output_root)
        if introspect.alpr_stamp(d, "ocr_conf") == OCR_CONF_METHOD
    ]


def relabel_steps(ctx: PlaybookContext) -> list[Step]:
    """Re-apply the plate gate (``configs/alpr.json``) to every re-scored
    session: re-run the DVSA harvest (labels are cached, so a changed gate
    costs no API calls), apply it to the per-track records, re-aggregate,
    then refresh the showcase. Sessions not yet re-scored are left out --
    run the rescore playbook first. Raises ``ValueError`` when there is
    nothing to relabel."""
    sessions = sessions_rescored(ctx.output_root)
    if not sessions:
        raise ValueError(
            "nothing to relabel: no session has the corrected plate confidence yet "
            "(run the rescore playbook first)"
        )
    steps: list[Step] = []
    for d in sessions:
        sd = str(d)
        steps += [
            Step(f"DVSA lookup: {d.name}", job=JobSpec("dvsa-label", [sd])),
            Step(f"Apply DVSA labels: {d.name}", job=JobSpec("dvsa-apply", [sd])),
            Step(f"Per-vehicle aggregation: {d.name}", job=JobSpec("vehicles", [sd])),
        ]

    async def refresh() -> StepResult:
        return await refresh_showcase(ctx.showcase_url)

    steps.append(Step("Refresh showcase", action=refresh))
    return steps


def platecheck_steps(ctx: PlaybookContext) -> list[Step]:
    """Apply the plate-colour check (review E1.3) and the current plate gate
    (``configs/alpr.json``, e.g. the combined gate of E1.4) to every
    session with ALPR output: ``alpr-colour`` on every session first -- the
    combined gate counts plate support across all sessions' rollups, so they
    must all be updated before any DVSA harvest -- then dvsa-label ->
    dvsa-apply -> vehicles per session, then a showcase refresh. Plates newly
    passing the gate cost DVSA lookups; cached plates cost none. Raises
    ``ValueError`` when no session has ALPR output."""
    sessions = sessions_with_alpr(ctx.output_root)
    if not sessions:
        raise ValueError("nothing to check: no session has ALPR output yet")
    steps = [
        Step(f"Plate-colour check: {d.name}", job=JobSpec("alpr-colour", [str(d)]))
        for d in sessions
    ]
    for d in sessions:
        sd = str(d)
        steps += [
            Step(f"DVSA lookup: {d.name}", job=JobSpec("dvsa-label", [sd])),
            Step(f"Apply DVSA labels: {d.name}", job=JobSpec("dvsa-apply", [sd])),
            Step(f"Per-vehicle aggregation: {d.name}", job=JobSpec("vehicles", [sd])),
        ]

    async def refresh() -> StepResult:
        return await refresh_showcase(ctx.showcase_url)

    steps.append(Step("Refresh showcase", action=refresh))
    return steps


# name -> metadata for the launcher + the server's validation/gating.
PLAYBOOKS: dict[str, dict[str, Any]] = {
    "enrich": {"label": "Enrich a session", "needs_session": True, "destructive": False},
    "build-train": {
        "label": "Build corpus + train CNN",
        "needs_session": False,
        "destructive": False,
    },
    "roll": {
        "label": "Roll session + pull (restarts the camera)",
        "needs_session": False,
        "destructive": True,
    },
    "promote": {"label": "Promote best model", "needs_session": False, "destructive": True},
    "reinfer": {
        "label": "Re-infer all + refresh showcase",
        "needs_session": False,
        "destructive": False,
    },
    "guard": {
        "label": "Stationary-vehicle guard, changed crops only (all sessions)",
        "needs_session": False,
        "destructive": False,
    },
    "rescore": {
        "label": "Re-score plate confidence (all sessions)",
        "needs_session": False,
        "destructive": False,
    },
    "relabel": {
        "label": "Re-apply plate gate (all sessions)",
        "needs_session": False,
        "destructive": False,
    },
    "platecheck": {
        "label": "Plate-colour check + plate gate (all sessions)",
        "needs_session": False,
        "destructive": False,
    },
}


def build_playbook(
    name: str,
    ctx: PlaybookContext,
    *,
    session: str | None = None,
    old_session: str | None = None,
    run_name: str | None = None,
    max_per_car: int | None = None,
) -> tuple[str, list[Step]]:
    """Resolve a playbook ``name`` (+ params) to a ``(label, steps)`` pair.

    The server supplies ``ctx`` (paths + device config) and resolves any live
    state (e.g. the current session for ``roll``) before calling. Raises
    :class:`ValueError` for an unknown name, a missing required param, or
    work that can't be done (enriching a session that hasn't ended).
    """
    if name == "enrich":
        if not session:
            raise ValueError("enrich requires a session")
        session_dir = ctx.output_root / session
        reason = not_finalised_reason(session_dir)
        if reason is not None:
            raise ValueError(reason)
        return f"Enrich {session}", enrich_steps(str(session_dir))
    if name == "build-train":
        if max_per_car is not None and (
            isinstance(max_per_car, bool) or not isinstance(max_per_car, int) or max_per_car < 1
        ):
            raise ValueError(f"max_per_car must be a positive whole number, got {max_per_car!r}")
        mmdd = datetime.now().strftime("%m%d")
        # A capped build gets its own dirs, so it never overwrites the same
        # day's uncapped corpus or run (the A/B needs both).
        suffix = f"_cap{max_per_car}" if max_per_car else ""
        corpus_dir = str(ctx.runs_dir / f"uk_crops_{mmdd}_576{suffix}")
        out_dir = str(ctx.runs_dir / f"uk_make_{mmdd}_b6{suffix}")
        return f"Build + train -> {out_dir}", build_train_steps(
            corpus_dir, out_dir, output_root=str(ctx.output_root), max_per_car=max_per_car
        )
    if name == "roll":
        if not old_session:
            raise ValueError("roll requires the current live session")
        return f"Roll + pull {old_session}", roll_and_pull_steps(old_session, ctx)
    if name == "promote":
        label = f"Promote {run_name}" if run_name else "Promote best model"
        return label, promote_steps(ctx, run_name)
    if name == "reinfer":
        return "Re-infer all sessions + refresh showcase", reinfer_steps(ctx)
    if name == "guard":
        steps = guard_steps(ctx)
        n = len({s.job.args[0] for s in steps if s.job is not None})
        return f"Stationary-vehicle guard on {n} sessions (changed crops only)", steps
    if name == "rescore":
        return "Re-score plate confidence + DVSA", rescore_steps(ctx)
    if name in ("relabel", "platecheck"):
        from streettracker.analysis.alpr.gate import resolve_plate_gate

        # Resolve the gate now so a malformed configs/alpr.json is refused at
        # submit, not after the first DVSA step.
        gate, source = resolve_plate_gate()
        if name == "relabel":
            return f"Re-apply plate gate: {gate.describe()} ({source})", relabel_steps(ctx)
        return (
            f"Plate-colour check + plate gate: {gate.describe()} ({source})",
            platecheck_steps(ctx),
        )
    raise ValueError(f"unknown playbook: {name!r}")
