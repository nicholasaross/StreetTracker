"""Reading the plates in a closed StreetTracker session.

``streettracker alpr-run`` finds the plate in each ``*_main_*.jpg`` snap with
``open-image-models`` (ONNX) and reads it with ``fast-plate-ocr`` (ONNX). The
session's files call that the ``preferred`` pipeline, from when there was a
second one to compare it with.

Dev-box only, never on the live runtime path. Install with the ``alpr``
extra: ``uv sync --extra alpr --extra dev``.

Outputs land sidecar to the session, so nothing in
``<session>_data.json`` / ``<session>_summary.html`` is modified.

Ported from NanoTracker's ``alpr/`` package.
"""
