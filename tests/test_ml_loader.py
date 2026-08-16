from unittest.mock import MagicMock, patch

import torch

from app.core.config import Settings
from app.services.ml.loader import load_models


def test_load_models_populates_registry_with_miewid():
    settings = Settings(ml_models_enabled=True, ml_device="cpu")
    fake_miewid = MagicMock()
    fake_xfeat = MagicMock()
    fake_xfeat.net = MagicMock()
    fake_xfeat.net.to.return_value = fake_xfeat.net
    fake_xfeat.net.eval.return_value = fake_xfeat.net

    with (
        patch("app.services.ml.loader.MiewIdEmbedder.load", return_value=fake_miewid),
        patch("app.services.ml.xfeat_matcher.XFeat", return_value=fake_xfeat),
    ):
        registry = load_models(settings)

    assert registry.device == torch.device("cpu")
    assert registry.miewid is fake_miewid
    assert registry.xfeat.model is fake_xfeat
    assert not hasattr(registry, "mega_descriptor")
