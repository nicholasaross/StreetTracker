"""Everything the panel shows about this PC, read from disk in one pass.

Read-only: :func:`local_snapshot` puts together the sessions
(:mod:`~streettracker.control.local_sessions`), the corpora, the training runs
and the production model (:mod:`~streettracker.control.training`), and the two
recommendations drawn from them (:mod:`~streettracker.control.recommend`).

What it reads is kept by file mtime (:mod:`~streettracker.control.read_cache`),
so the background rescan is cheap even with many sessions: a closed session's
``data.json`` is parsed exactly once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from streettracker.control.local_sessions import SessionInfo, list_local_sessions
from streettracker.control.recommend import promote_recommendation, retrain_recommendation
from streettracker.control.training import corpus_info, latest_corpus, model_info, training_runs


def local_snapshot(
    output_root: Path,
    runs_dir: Path,
    model_path: Path | None = None,
    *,
    allow_torch: bool = True,
) -> dict[str, Any]:
    """All local introspection in one dict, ready to cache + serialise.

    Composes the session list, latest corpus, production-model metadata,
    training-run summaries, and the two recommendations.
    """
    sessions = list_local_sessions(output_root)
    corpus = latest_corpus(runs_dir)
    model = model_info(model_path, allow_torch=allow_torch)
    runs = training_runs(runs_dir)
    # The corpus the production model actually trained on (named in its
    # sidecar), for the model card -- not whichever corpus is newest.
    trained_name = (model.trained_corpus or {}).get("name") if model else None
    model_corpus = corpus_info(runs_dir / str(trained_name)) if trained_name else None
    return {
        "sessions": [s.to_json_dict() for s in sessions],
        "corpus": corpus.to_json_dict() if corpus else None,
        "model_corpus": model_corpus.to_json_dict() if model_corpus else None,
        "model": model.to_json_dict() if model else None,
        "runs": [r.to_json_dict() for r in runs],
        "recommendations": {
            "retrain": retrain_recommendation(corpus, model).to_json_dict(),
            "promote": promote_recommendation(model, runs).to_json_dict(),
        },
        "totals": _session_totals(sessions),
    }


def _session_totals(sessions: list[SessionInfo]) -> dict[str, int]:
    return {
        "n_sessions": len(sessions),
        "n_tracks": sum(s.n_tracks for s in sessions),
        "n_cars": sum(s.n_cars for s in sessions),
        "n_persons": sum(s.n_persons for s in sessions),
        "n_vehicle_snaps": sum(s.n_vehicle_snaps for s in sessions),
        "n_person_snaps": sum(s.n_person_snaps for s in sessions),
        "n_enriched": sum(1 for s in sessions if s.has_makemodel),
    }
