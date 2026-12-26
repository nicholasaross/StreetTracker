"""The training loop behind ``streettracker makemodel-train-uk``.

One pass over the training crops, one over the validation crops, and the
settings of a run. :func:`~streettracker.analysis.makemodel.uk_dataset.train_uk_make`
puts them together: AdamW with cosine LR decay, mixed precision, cross-entropy
with inverse-frequency class weighting so the long tail of rare makes isn't
drowned out, and early stopping on validation top-1.

Neither pass names a head, so they serve any head set. This is an off-device
dev-box task, never imported by the Orin runtime.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch
from torch import nn

from streettracker.analysis.makemodel.model import DEFAULT_ARCH, MakeModelNet

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch.utils.data import DataLoader

_TOPKS = (1, 5)


@dataclasses.dataclass(frozen=True, slots=True)
class TrainConfig:
    """Hyperparameters for a fine-tune run (defaults = design doc §5.5)."""

    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-4
    weight_decay: float = 1e-2
    input_size: int = 224
    backbone: str = DEFAULT_ARCH
    num_workers: int = 4
    amp: bool = True
    dropout: float = 0.2
    pretrained: bool = True
    class_weighting: bool = True
    patience: int = 5
    seed: int = 0
    force_cpu: bool = False
    # Freeze the backbone and train only the head(s) -- a linear probe.
    # Strong regulariser on small data (the UK make set), where a full
    # fine-tune memorises the few train cars.
    freeze_backbone: bool = False


def inverse_freq_weights(counts: list[int]) -> torch.Tensor:
    """Per-class weights ∝ 1/frequency (the sklearn-'balanced' formula
    ``total / (n_classes * count)``), so the *per-sample* average weight
    is 1 and the loss scale stays comparable to the unweighted case.

    A class with zero samples would otherwise divide by zero; clamp the
    denominator at 1.
    """
    counts_t = torch.tensor(counts, dtype=torch.float32)
    total = counts_t.sum()
    n = len(counts)
    return total / (counts_t.clamp(min=1.0) * n)


def topk_correct(
    logits: torch.Tensor, target: torch.Tensor, ks: Iterable[int] = _TOPKS
) -> dict[int, int]:
    """Count, per k, how many rows have the true label in their top-k."""
    ks = tuple(ks)
    maxk = min(max(ks), logits.shape[1])
    _, pred = logits.topk(maxk, dim=1)  # (B, maxk) indices, high->low
    hit = pred.eq(target.view(-1, 1))  # (B, maxk) bool
    out: dict[int, int] = {}
    for k in ks:
        kk = min(k, maxk)
        out[k] = int(hit[:, :kk].any(dim=1).sum().item())
    return out


def train_one_epoch(
    model: MakeModelNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    head_losses: dict[str, nn.Module],
    device: torch.device,
    scaler: torch.amp.GradScaler,
    *,
    amp: bool,
) -> float:
    """One training pass; returns mean total loss over the run batches."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        # Heads come from head_losses, so this loop serves any head set.
        targets = {h: targets[h].to(device, non_blocking=True) for h in head_losses}

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            out = model(images)
            loss = torch.stack([head_losses[h](out[h], targets[h]) for h in head_losses]).sum()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: MakeModelNet,
    loader: DataLoader,
    device: torch.device,
    *,
    amp: bool = False,
) -> dict[str, dict[int, float]]:
    """Per-head top-1 / top-5 accuracy over the val set. Returns
    ``{"make": {1: acc, 5: acc}}`` for a net with a ``make`` head."""
    model.eval()
    heads = tuple(model.head_sizes)
    correct: dict[str, dict[int, int]] = {h: dict.fromkeys(_TOPKS, 0) for h in heads}
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            out = model(images)
        for head in heads:
            tgt = targets[head].to(device, non_blocking=True)
            batch_hits = topk_correct(out[head], tgt, _TOPKS)
            for k in _TOPKS:
                correct[head][k] += batch_hits[k]
        total += images.shape[0]

    total = max(total, 1)
    return {h: {k: correct[h][k] / total for k in _TOPKS} for h in heads}
