from unittest.mock import MagicMock

import torch
import torch.nn.functional as F

from app.core.ml_state import ModelRegistry
from app.services.ml.diagnostics import check_models


def _ok_registry() -> ModelRegistry:
    mega_descriptor = MagicMock()
    mega_descriptor.device = torch.device("cpu")
    mega_descriptor.img_size = 384
    mega_descriptor.encode.return_value = F.normalize(torch.ones(1, 1536), dim=1)

    xfeat = MagicMock()
    xfeat.device = torch.device("cpu")
    xfeat.square_size = 512
    xfeat.top_k = 64
    xfeat.model.detectAndCompute.return_value = [
        {"keypoints": torch.zeros(3, 2), "descriptors": torch.zeros(3, 64), "scores": torch.zeros(3)}
    ]

    return ModelRegistry(
        mega_descriptor=mega_descriptor,
        xfeat=xfeat,
        device=torch.device("cpu"),
    )


def test_check_models_returns_ok_for_healthy_registry():
    result = check_models(_ok_registry())

    assert result.status == "ok"
    assert result.device == "cpu"
    assert result.mega_descriptor.status == "ok"
    assert result.mega_descriptor.embedding_dim == 1536
    assert result.xfeat.status == "ok"
    assert result.xfeat.keypoints_detected == 3


def test_check_models_reports_mega_descriptor_failure():
    registry = _ok_registry()
    registry.mega_descriptor.encode.side_effect = RuntimeError("boom")

    result = check_models(registry)

    assert result.status == "error"
    assert result.mega_descriptor.status == "error"
    assert result.mega_descriptor.detail == "boom"
    assert result.xfeat.status == "ok"
