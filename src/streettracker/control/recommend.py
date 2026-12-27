"""*Should I retrain? Should I promote?* Each answer is a verdict plus the
evidence numbers behind it, drawn from the corpus, the production model and the
training runs (:mod:`streettracker.control.training`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from streettracker.control.training import (
    CorpusInfo,
    ModelInfo,
    TrainingRunInfo,
    normalize_crop_mode,
)


@dataclass(slots=True)
class Recommendation:
    kind: str  # "retrain" | "promote"
    verdict: str  # "recommend" | "hold" | "unknown"
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


# Defaults for "is corpus growth worth a retrain?" — any one tripping is enough.
RETRAIN_CARS_PCT = 0.15
RETRAIN_MAKES_DELTA = 3
RETRAIN_CROPS_DELTA = 5000
# Minimum val make@1 gain for a candidate to be worth promoting.
PROMOTE_MARGIN = 0.005


def retrain_recommendation(
    corpus: CorpusInfo | None,
    model: ModelInfo | None,
    *,
    cars_pct: float = RETRAIN_CARS_PCT,
    makes_delta: int = RETRAIN_MAKES_DELTA,
    crops_delta: int = RETRAIN_CROPS_DELTA,
) -> Recommendation:
    """Should the corpus be rebuilt + the CNN retrained?

    Compares the latest corpus against the corpus the production model was
    trained on (recorded in the model sidecar at promotion). With no recorded
    baseline — e.g. the current manually-promoted model — the verdict is
    ``unknown`` but the current corpus size is still surfaced.
    """
    if corpus is None:
        return Recommendation(
            "retrain", "unknown", "No UK crop corpus found under runs/ (build one first).", {}
        )
    current = {"n_cars": corpus.n_cars, "n_makes": corpus.n_makes, "n_crops": corpus.n_crops}
    trained = model.trained_corpus if model else None
    if not isinstance(trained, dict) or trained.get("n_cars") is None:
        return Recommendation(
            "retrain",
            "unknown",
            "Production model has no recorded training corpus — promote a model "
            "through the panel to start tracking growth. Current corpus: "
            f"{corpus.n_cars} cars / {corpus.n_makes} makes / {corpus.n_crops} crops.",
            {"current": current},
        )

    base_cars = max(int(trained.get("n_cars") or 0), 1)
    d_cars = corpus.n_cars - int(trained.get("n_cars") or 0)
    pct = d_cars / base_cars
    d_makes = corpus.n_makes - int(trained.get("n_makes") or 0)
    d_crops = corpus.n_crops - int(trained.get("n_crops") or 0)

    tripped = []
    if pct >= cars_pct:
        tripped.append(f"+{d_cars} cars ({pct:.0%} ≥ {cars_pct:.0%})")
    if d_makes >= makes_delta:
        tripped.append(f"+{d_makes} makes (≥ {makes_delta})")
    if d_crops >= crops_delta:
        tripped.append(f"+{d_crops} crops (≥ {crops_delta})")

    evidence = {
        "trained": trained,
        "current": current,
        "deltas": {"cars": d_cars, "cars_pct": round(pct, 4), "makes": d_makes, "crops": d_crops},
        "thresholds": {"cars_pct": cars_pct, "makes": makes_delta, "crops": crops_delta},
    }
    if tripped:
        return Recommendation(
            "retrain", "recommend", "Corpus grew: " + "; ".join(tripped) + ".", evidence
        )
    return Recommendation(
        "retrain",
        "hold",
        f"Corpus growth below threshold (+{d_cars} cars, +{d_makes} makes, +{d_crops} crops).",
        evidence,
    )


def fresh_compare(run: TrainingRunInfo, model: ModelInfo | None) -> dict[str, Any] | None:
    """``run``'s head-to-head report, if it was made against the CURRENT
    production checkpoint (same size + mtime); a report against a model
    that has since been replaced is stale."""
    report = run.compare
    if not report or model is None:
        return None
    prod = report.get("production") or {}
    if prod.get("size") != model.size or abs(float(prod.get("mtime") or 0) - model.mtime) > 1.0:
        return None
    return report


def _is_new_run(run: TrainingRunInfo, model: ModelInfo | None) -> bool:
    """Trained after the current production model was installed."""
    return model is None or run.mtime > model.mtime


def _by_head_to_head(
    model: ModelInfo | None, runs: list[TrainingRunInfo], margin: float
) -> Recommendation | None:
    """What the best fresh head-to-head says, or ``None`` without one."""
    compared = [(r, rep) for r in runs if (rep := fresh_compare(r, model)) is not None]
    if not compared:
        return None
    run, rep = max(compared, key=lambda x: x[1]["delta"]["candidate_minus_production"])
    d = rep["delta"]["candidate_minus_production"]
    lo, hi = rep["delta"].get("ci95") or [None, None]
    cand, prod = rep.get("candidate_track_acc"), rep.get("production_track_acc")
    evidence = {
        "candidate": {"name": run.name, "crop_mode": run.crop_mode},
        "head_to_head": rep,
        "margin": margin,
    }
    head = (
        f"{run.name} vs production on {rep.get('n_cars')} held-out cars "
        f"({rep.get('n_tracks')} tracks): per-track make@1 "
        f"{_pct(cand)} vs {_pct(prod)} ({100 * d:+.1f} pp, 95% CI "
        f"{_pp(lo)}..{_pp(hi)})"
    )
    if d >= margin and lo is not None and lo > 0:
        return Recommendation("promote", "recommend", head + " — a clear win.", evidence)
    return Recommendation("promote", "hold", head + " — not a clear win over production.", evidence)


def _needs_a_head_to_head(
    model: ModelInfo | None, runs: list[TrainingRunInfo]
) -> Recommendation | None:
    """The answer when a new run used another crop family than production, or
    ``None`` when none did."""
    prod_mode = normalize_crop_mode(model.crop_mode if model else None)
    cross = [r for r in runs if r.crop_mode != prod_mode and _is_new_run(r, model)]
    if not cross:
        return None
    run = cross[0]  # runs are newest-first
    return Recommendation(
        "promote",
        "unknown",
        f"{run.name} was trained on {run.crop_mode}-anchored crops but production on "
        f"{prod_mode} crops, so their val make@1 scores aren't comparable (different "
        f"crops, val cars and makes). Run the head-to-head (makemodel-compare) before "
        f"promoting.",
        {
            "candidate": {
                "name": run.name,
                "val_make_top1": run.best_val_make_top1,
                "crop_mode": run.crop_mode,
            },
            "production": {"crop_mode": prod_mode},
            "needs": "makemodel-compare",
        },
    )


def _by_val_score(
    model: ModelInfo | None, runs: list[TrainingRunInfo], margin: float
) -> Recommendation:
    """The best run of production's crop family against production, each by the
    val make@1 its training recorded."""
    prod_mode = normalize_crop_mode(model.crop_mode if model else None)
    same_crops = [r for r in runs if r.crop_mode == prod_mode]
    if not same_crops:
        return Recommendation(
            "promote", "unknown", "No training run shares production's crop mode.", {}
        )
    best = max(same_crops, key=lambda r: r.best_val_make_top1 or 0.0)
    cand_acc = best.best_val_make_top1 or 0.0
    prod_acc = model.val_make_top1 if model else None
    candidate = {"name": best.name, "val_make_top1": cand_acc, "n_makes": best.n_makes}

    if prod_acc is None:
        return Recommendation(
            "promote",
            "unknown",
            f"Best candidate {best.name} scores make@1 {cand_acc:.3f}, but the production "
            "model's accuracy is unknown (no sidecar) — can't compare.",
            {"candidate": candidate, "production": None},
        )

    delta = cand_acc - prod_acc
    evidence = {
        "candidate": candidate,
        "production": {"val_make_top1": prod_acc},
        "delta": round(delta, 4),
        "margin": margin,
    }
    if delta >= margin:
        return Recommendation(
            "promote",
            "recommend",
            f"{best.name} make@1 {cand_acc:.3f} beats production {prod_acc:.3f} "
            f"(+{delta:.3f} ≥ {margin:.3f}).",
            evidence,
        )
    return Recommendation(
        "promote",
        "hold",
        f"Best candidate {best.name} ({cand_acc:.3f}) does not beat production "
        f"{prod_acc:.3f} by ≥ {margin:.3f}.",
        evidence,
    )


def promote_recommendation(
    model: ModelInfo | None,
    runs: list[TrainingRunInfo],
    *,
    margin: float = PROMOTE_MARGIN,
) -> Recommendation:
    """Should the best training run replace the production model?

    Precedence: (1) a fresh ``makemodel-compare`` head-to-head decides --
    same held-out cars, each model with its own crops; recommend only if the
    per-track gain clears ``margin`` AND its 95 % CI excludes zero. (2) A new
    run trained on a different crop family than production can't be judged
    by val make@1 (different crops, val cars and makes -- the 2026-09-24
    stale-crop finding), so the verdict is "unknown: run the head-to-head".
    (3) Otherwise the legacy val make@1 comparison among same-crop runs.
    """
    scored = [r for r in runs if r.best_val_make_top1 is not None]
    if not scored:
        return Recommendation("promote", "unknown", "No scored training runs under runs/.", {})
    return (
        _by_head_to_head(model, scored, margin)
        or _needs_a_head_to_head(model, scored)
        or _by_val_score(model, scored, margin)
    )


def _pct(v: float | None) -> str:
    return f"{100 * v:.1f}%" if v is not None else "?"


def _pp(v: float | None) -> str:
    return f"{100 * v:+.1f}" if v is not None else "?"


def promote_candidate(
    model: ModelInfo | None, runs: list[TrainingRunInfo]
) -> tuple[TrainingRunInfo | None, str]:
    """The run the no-argument "Promote best model" action should promote:
    the recommendation's candidate (the head-to-head winner, else the best
    same-crop run by val make@1) -- or ``(None, reason)`` when the only new
    run can't be compared with production yet, so a one-click promote never
    swaps in a model on an incomparable score. A "hold" verdict still
    returns its candidate: the confirm-gated click is the operator's call,
    as before. (Promoting a NAMED run is always the operator's call.)"""
    rec = promote_recommendation(model, runs)
    if rec.evidence.get("needs") == "makemodel-compare":
        return None, rec.reason
    name = (rec.evidence.get("candidate") or {}).get("name")
    if name is None:
        return None, rec.reason
    run = next((r for r in runs if r.name == name), None)
    return (run, rec.reason) if run is not None else (None, f"run {name} not found")
