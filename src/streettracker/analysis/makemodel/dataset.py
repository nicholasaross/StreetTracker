"""From a square crop to the tensor the classifiers take.

Shared by training (:mod:`uk_dataset`) and inference (:mod:`session_infer`).
The crops themselves are cut by :class:`~.cropper.VehicleCropper`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from PIL import Image as PILImage

# EfficientNet's ImageNet pretrain expects these normalisation stats; the
# fine-tune keeps them so the backbone weights stay valid.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_INPUT_SIZE = 224


def build_train_transform(
    input_size: int = DEFAULT_INPUT_SIZE,
) -> Callable[[PILImage.Image], torch.Tensor]:
    """Augmentation pipeline from design doc §5.4.

    Rotation first (on the full PIL image), then a random-resized crop
    that trims most of the rotation's black corners, then colour jitter.
    **No horizontal flip** -- mirroring a right-hand-drive car is a domain
    mismatch.
    """
    from torchvision import transforms  # type: ignore[import-untyped]  # no py.typed

    return transforms.Compose(
        [
            transforms.RandomRotation(degrees=5),  # cars sit oblique on-scene
            transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_eval_transform(
    input_size: int = DEFAULT_INPUT_SIZE,
) -> Callable[[PILImage.Image], torch.Tensor]:
    """Deterministic val/inference transform: resize, centre-crop,
    normalise. No augmentation."""
    from torchvision import transforms  # type: ignore[import-untyped]  # no py.typed

    return transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
