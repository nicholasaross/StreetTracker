"""The classifiers' image preprocessing."""

from __future__ import annotations

import pytest
from PIL import Image

# torch / torchvision aren't installed in CI's fast job; skip there.
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from streettracker.analysis.makemodel.dataset import (  # noqa: E402
    build_eval_transform,
    build_train_transform,
)


def test_transforms_produce_normalised_chw_tensor() -> None:
    pil = Image.new("RGB", (300, 200), (128, 64, 32))
    for transform in (build_train_transform(), build_eval_transform()):
        out = transform(pil)
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, 224, 224)
        assert out.dtype == torch.float32
