"""The classifiers' network: an EfficientNet backbone with linear heads.

The make, body-type and colour models are all this network, each with one
head, trained by ``makemodel-train-uk --target ...`` on this street's own
crops. They work from pixels alone, so they cover the cars whose plate can't
be read. A make they predict is recorded with ``make_model_source = "cnn"``,
apart from the register's ``"dvsa"``.

``head_sizes`` names the heads, so a net can carry several over the
backbone's one feature vector.

This module is a leaf: it imports torch at module scope and is only
pulled in by the training / inference entry points, never by the
``analysis.makemodel`` package init or any device-runtime path, so the
import cost is paid only when you are actually doing ML.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import (  # type: ignore[import-untyped]  # torchvision ships no py.typed
    EfficientNet_B0_Weights,
    EfficientNet_B4_Weights,
    EfficientNet_B5_Weights,
    EfficientNet_B6_Weights,
    EfficientNet_B7_Weights,
    efficientnet_b0,
    efficientnet_b4,
    efficientnet_b5,
    efficientnet_b6,
    efficientnet_b7,
)

# Arch names live torch-free in archs.py (so config/CLI/tests can validate
# a --backbone choice without importing torch) and are re-exported here;
# _BACKBONES below binds each to its torchvision constructor.
from streettracker.analysis.makemodel.archs import DEFAULT_ARCH, SUPPORTED_ARCHS

# Bumped whenever the on-disk checkpoint layout changes incompatibly.
# load_checkpoint refuses formats it does not understand rather than
# silently mis-loading a future schema.
CHECKPOINT_FORMAT = 1

# Backbone name -> (constructor, ImageNet weights). EfficientNet's
# compound scaling pairs a larger backbone with a higher native input
# resolution -- B0@224, B4@380, B5@456, B6@528, B7@600 -- so a
# higher-resolution crop set wants the matching backbone, not just a
# bigger input fed to B0. feature_dim is read off each backbone's own
# classifier, so the heads adapt (B0=1280, B4=1792, B5=2048, B6=2304,
# B7=2560) with no per-arch wiring.
_BACKBONES = {
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_b4": (efficientnet_b4, EfficientNet_B4_Weights.IMAGENET1K_V1),
    "efficientnet_b5": (efficientnet_b5, EfficientNet_B5_Weights.IMAGENET1K_V1),
    "efficientnet_b6": (efficientnet_b6, EfficientNet_B6_Weights.IMAGENET1K_V1),
    "efficientnet_b7": (efficientnet_b7, EfficientNet_B7_Weights.IMAGENET1K_V1),
}
# Keep the torch-free name list (archs.py) and the constructor mapping in lockstep.
assert tuple(_BACKBONES) == SUPPORTED_ARCHS


class MakeModelNet(nn.Module):
    """EfficientNet with parallel per-attribute classification heads.

    ``head_sizes`` maps a head name to its class count, e.g.
    ``{"make": 62}``. :meth:`forward` returns a dict of
    raw logits keyed by the same names, so the trainer can apply a
    per-head loss (and weight the heads independently) and the
    inference path can argmax / softmax each head on its own.

    ``dropout`` is the rate applied before each head's linear layer;
    0.2 matches torchvision's EfficientNet-B0 ImageNet classifier.

    ``pretrained`` loads ImageNet-1k backbone weights (a torchvision
    hub download on first use). Set ``False`` for from-checkpoint
    reconstruction and for offline unit tests -- the conv stack still
    builds, just randomly initialised.

    ``arch`` selects the EfficientNet backbone: ``"efficientnet_b0"``
    (default, 224 px) or the compound-scaled ``"efficientnet_b4"`` /
    ``"efficientnet_b5"`` for the higher-resolution UK crop sets. The
    head widths follow the backbone's feature dim automatically.
    """

    def __init__(
        self,
        head_sizes: Mapping[str, int],
        *,
        dropout: float = 0.2,
        pretrained: bool = True,
        arch: str = DEFAULT_ARCH,
    ) -> None:
        super().__init__()
        if not head_sizes:
            raise ValueError("head_sizes must contain at least one head")
        bad = {name: n for name, n in head_sizes.items() if n <= 0}
        if bad:
            raise ValueError(f"head class counts must be positive, got {bad}")
        if arch not in _BACKBONES:
            raise ValueError(f"unsupported backbone arch {arch!r}; known: {sorted(_BACKBONES)}")

        constructor, weights_enum = _BACKBONES[arch]
        weights = weights_enum if pretrained else None
        backbone = constructor(weights=weights)
        self.arch = arch

        # efficientnet_b0.classifier == Sequential(Dropout, Linear(1280, 1000)).
        # Read the feature width off the ImageNet head, then strip it:
        # backbone(x) thereafter returns the pooled 1280-d feature vector
        # (features -> avgpool -> flatten all run before .classifier).
        classifier = backbone.classifier
        assert isinstance(classifier, nn.Sequential)  # noqa: S101 - torchvision contract
        final = classifier[-1]
        assert isinstance(final, nn.Linear)  # noqa: S101
        self.feature_dim: int = final.in_features
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        # Preserve insertion order so checkpoint round-trips and the
        # trainer's per-head loss list stay aligned with the heads.
        self.head_sizes: dict[str, int] = dict(head_sizes)
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Dropout(p=dropout),
                    nn.Linear(self.feature_dim, n_classes),
                )
                for name, n_classes in self.head_sizes.items()
            }
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        return {name: head(features) for name, head in self.heads.items()}


def save_checkpoint(
    model: MakeModelNet,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Serialise ``model`` plus the architecture metadata needed to
    reconstruct it.

    ``metadata`` is an opaque dict the trainer fills with the class
    names, the input size, the crop settings, the val score, etc. It is
    stored verbatim and
    returned by :func:`load_checkpoint`. Keep it to plain
    JSON-compatible primitives so the checkpoint loads under torch's
    ``weights_only`` safe unpickler.
    """
    ckpt: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "arch": model.arch,
        "head_sizes": dict(model.head_sizes),
        "state_dict": model.state_dict(),
        "metadata": dict(metadata) if metadata is not None else {},
    }
    torch.save(ckpt, path)


def load_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[MakeModelNet, dict[str, Any]]:
    """Reconstruct a :class:`MakeModelNet` and its metadata from disk.

    The backbone is built *without* ImageNet weights (``pretrained=
    False``) since the saved ``state_dict`` immediately overwrites
    them -- so loading is offline and skips the hub download. Returns
    the model (already moved to ``map_location`` and in ``eval`` mode)
    and the verbatim metadata dict.
    """
    # weights_only=True: our checkpoint is tensors + plain primitives,
    # so it loads under the safe unpickler and we never exec arbitrary
    # pickled classes from a model file.
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    fmt = ckpt.get("format")
    if fmt != CHECKPOINT_FORMAT:
        raise ValueError(
            f"unsupported checkpoint format {fmt!r} (this build understands {CHECKPOINT_FORMAT})"
        )
    arch = ckpt.get("arch")
    if arch not in _BACKBONES:
        raise ValueError(
            f"checkpoint arch {arch!r} is not a supported backbone {sorted(_BACKBONES)}"
        )

    model = MakeModelNet(ckpt["head_sizes"], pretrained=False, arch=arch)
    model.load_state_dict(ckpt["state_dict"])
    model.to(map_location)
    model.eval()
    return model, dict(ckpt.get("metadata", {}))
