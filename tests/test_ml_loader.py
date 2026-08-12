from unittest.mock import MagicMock, patch

import torch

from app.core.config import Settings
from app.services.ml.loader import load_models


def test_load_models_populates_registry():
    settings = Settings(ml_models_enabled=True, ml_device="cpu")
    fake_backbone = MagicMock()
    fake_xfeat = MagicMock()
    fake_xfeat.net = MagicMock()
    fake_xfeat.net.to.return_value = fake_xfeat.net
    fake_xfeat.net.eval.return_value = fake_xfeat.net

    with (
        patch("app.services.ml.mega_descriptor.timm.create_model", return_value=fake_backbone),
        patch("app.services.ml.xfeat_matcher.XFeat", return_value=fake_xfeat),
    ):
        registry = load_models(settings)

    assert registry.device == torch.device("cpu")
    assert registry.mega_descriptor.backbone is fake_backbone
    assert registry.xfeat.model is fake_xfeat
    fake_backbone.eval.assert_called_once()
    fake_backbone.to.assert_called_once_with(torch.device("cpu"))
