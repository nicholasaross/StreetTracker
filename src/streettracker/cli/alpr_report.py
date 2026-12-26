"""Render ``<session>_alpr_report.html`` from a session directory's ALPR
sidecar files.

    streettracker alpr-report <session_dir>

Ported from NanoTracker's ``alpr/cli/report.py``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from streettracker.analysis.alpr.report import render_html
from streettracker.common.fileio import atomic_write_text, require_json
from streettracker.common.session_files import SessionFiles, existing_file


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="streettracker alpr-report",
        description=__doc__,
    )
    ap.add_argument("session_dir", type=Path)
    args = ap.parse_args(argv)

    session_dir: Path = args.session_dir
    if not session_dir.is_dir():
        print(f"not a directory: {session_dir}", file=sys.stderr)
        return 2

    files = SessionFiles(session_dir)
    alpr_path = existing_file(files.alpr)
    if alpr_path is None:
        print(
            f"no *_alpr.json in {session_dir}; run `streettracker alpr-run {session_dir}` first",
            file=sys.stderr,
        )
        return 1
    records = require_json(alpr_path)
    labels_path = existing_file(files.alpr_labels)
    labels: dict[str, dict] = require_json(labels_path) if labels_path else {}

    html = render_html(
        session_dir=session_dir,
        records=records,
        labels=labels,
        generated_at=dt.datetime.now().isoformat(timespec="seconds"),
    )
    atomic_write_text(files.alpr_report_html, html)
    print(f"[alpr-report] wrote {files.alpr_report_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
