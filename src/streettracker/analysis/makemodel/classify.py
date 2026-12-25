"""Make, body type and colour in one pass: ``streettracker classify``.

``makemodel``, ``bodytype`` and ``colour`` each open every 4K snap of a session
and crop it to the same car. Opening it is most of the work (30 ms, against 7 to
14 for the classifier), so this opens each snap once and gives the crop to all
three. It writes the files the three commands write, byte for byte, and is what
the control panel's enrich playbook runs (since 2026-12).

It takes only the arguments that mean the same to all three. To give one
classifier another checkpoint or threshold, run its own command.

CLI::

    streettracker classify <session_dir>
        [--only-changed] [--road-polygon PATH] [--limit N] [--cpu]
"""

from __future__ import annotations

import argparse

from streettracker.analysis.makemodel.bodytype_infer import BodyTypeInference
from streettracker.analysis.makemodel.colour_infer import ColourInference
from streettracker.analysis.makemodel.infer import MakeInference
from streettracker.analysis.makemodel.session_infer import run_commands, shared_arguments


def main(argv: list[str] | None = None) -> int:
    """CLI entry: ``streettracker classify <session_dir>``."""
    parser = argparse.ArgumentParser(
        prog="streettracker classify",
        description="Classify make, body type and colour in one pass over a session's snaps.",
        parents=[shared_arguments()],
        allow_abbrev=False,
    )
    parser.parse_args(argv)  # refuses what one of the three alone would take
    commands = (MakeInference(), BodyTypeInference(), ColourInference())
    return run_commands([(c, c.build_parser().parse_args(argv)) for c in commands], "classify")


if __name__ == "__main__":
    raise SystemExit(main())
