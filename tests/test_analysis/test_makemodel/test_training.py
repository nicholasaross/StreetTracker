"""The training loop: loss weighting, the top-k metric, and one pass of each
kind over an in-memory batch.

``train_uk_make`` puts them together; it is tested end to end in
``test_uk_dataset.py``. Everything runs with ``pretrained=False`` on the CPU, so
nothing touches the torchvision weight hub or a GPU.
"""

from __future__ import annotations

import math

import pytest

# torch / torchvision aren't installed in CI's fast job; skip there.
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from streettracker.analysis.makemodel.model import MakeModelNet  # noqa: E402
from streettracker.analysis.makemodel.training import (  # noqa: E402
    evaluate,
    inverse_freq_weights,
    topk_correct,
    train_one_epoch,
)

# Both passes serve any head set, so they are tested with two heads.
_HEADS = {"make": 2, "colour": 3}


def _tiny_loader(n_batches: int = 2) -> list[tuple[torch.Tensor, dict[str, torch.Tensor]]]:
    """In-memory stand-in for a DataLoader: (images, label-dict) batches."""
    return [
        (
            torch.randn(2, 3, 224, 224),
            {"make": torch.tensor([0, 1]), "colour": torch.tensor([0, 2])},
        )
        for _ in range(n_batches)
    ]


# ----------------------------------------------------------------------
# Loss weighting.


def test_inverse_freq_weights_upweights_rare_class() -> None:
    # counts: class0 rare (10), class1 common (90).
    w = inverse_freq_weights([10, 90])
    assert w[0] > w[1]
    # sklearn-'balanced' formula: total / (n_classes * count).
    assert torch.allclose(w, torch.tensor([5.0, 100.0 / 180.0]), atol=1e-4)
    # The per-sample average weight is normalised to 1.0.
    sample_weighted_mean = (10 * w[0] + 90 * w[1]) / 100
    assert math.isclose(float(sample_weighted_mean), 1.0, abs_tol=1e-5)


def test_inverse_freq_weights_zero_count_is_safe() -> None:
    w = inverse_freq_weights([0, 50])
    assert torch.isfinite(w).all()


# ----------------------------------------------------------------------
# Top-k metric.


def test_topk_correct_counts_hits() -> None:
    logits = torch.tensor(
        [
            [0.1, 0.9, 0.0, 0.0],  # pred 1
            [0.9, 0.1, 0.0, 0.0],  # pred 0
            [0.0, 0.0, 0.0, 1.0],  # pred 3
        ]
    )
    target = torch.tensor([1, 1, 3])
    hits = topk_correct(logits, target, (1, 5))
    assert hits[1] == 2  # rows 0 and 2 correct at top-1
    # top-5 is capped to n_classes=4; every target lands within top-4.
    assert hits[5] == 3


# ----------------------------------------------------------------------
# Train / eval loops (in-memory loader, CPU).


def test_train_one_epoch_returns_finite_loss() -> None:
    model = MakeModelNet(_HEADS, pretrained=False)
    losses = {h: torch.nn.CrossEntropyLoss() for h in _HEADS}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss = train_one_epoch(
        model, _tiny_loader(2), optimizer, losses, torch.device("cpu"), scaler, amp=False
    )
    assert isinstance(loss, float)
    assert math.isfinite(loss)


def test_evaluate_reports_per_head_accuracy_in_unit_range() -> None:
    model = MakeModelNet(_HEADS, pretrained=False)
    metrics = evaluate(model, _tiny_loader(2), torch.device("cpu"))
    assert set(metrics) == set(_HEADS)
    for head in _HEADS:
        assert set(metrics[head]) == {1, 5}
        for acc in metrics[head].values():
            assert 0.0 <= acc <= 1.0
