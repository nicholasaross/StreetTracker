"""Operator control panel — a standalone web app for driving StreetTracker's
operational procedures (session pulls, ALPR/DVSA enrichment, corpus rebuilds,
CNN training, model promotion) and watching them live.

Runs off-device on the dev box, alongside (but separate from) the showcase
site (:mod:`streettracker.web`). Its whole reason for existing is that these
procedures otherwise need a human driving Claude Code through the
PowerShell/SSH steps by hand — the panel executes them as subprocesses, parses
their stdout for live progress, and renders a rich information radiator so the
operator can run everything **without** an assistant attached.

Layout:

* :mod:`~streettracker.control.orin` — Orin SSH status (reuses the
  ``cli.pull`` ssh/inventory helpers, made non-fatal + timeout-bounded for the
  background poller).
* :mod:`~streettracker.control.introspect` — what this PC holds, in one
  snapshot: the session inventory + enrichment status
  (:mod:`~streettracker.control.local_sessions`), the training corpora, the
  training runs and the production model
  (:mod:`~streettracker.control.training`), and the retrain / promote
  recommendations derived from them (:mod:`~streettracker.control.recommend`).
  What it reads is kept until the file changes
  (:mod:`~streettracker.control.read_cache`).
* :mod:`~streettracker.control.jobs` — the subprocess job runner, and
  :mod:`~streettracker.control.playbooks` — the multi-step workflows on top.
* :mod:`~streettracker.control.progress` — per-command stdout progress parsers.
* :mod:`~streettracker.control.prompts` — the "Copy Claude prompt" text of a
  failed job.
* :mod:`~streettracker.control.history` — finished jobs and playbooks on disk.
* :mod:`~streettracker.control.server` — the ``aiohttp`` app + routes (those that
  act are localhost-only) + the ``streettracker control`` CLI entry point
  (mirrors :mod:`streettracker.web.server`).
* :mod:`~streettracker.control.autostart` — the scheduled tasks that start this panel
  and the showcase at logon, and :mod:`~streettracker.control.run_site`, which is
  what they run.
"""

from __future__ import annotations
