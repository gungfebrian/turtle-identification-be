from app.core.config import Settings
from app.core.device import resolve_device
from app.core.ml_state import ModelRegistry
from app.services.ml.miewid_embedder import MiewIdEmbedder
from app.services.ml.xfeat_matcher import XFeatMatcher


def load_models(settings: Settings) -> ModelRegistry:
    device = resolve_device(settings.ml_device)
    miewid = MiewIdEmbedder.load(settings, device)
    xfeat = XFeatMatcher.load(settings, device)
    return ModelRegistry(
        miewid=miewid,
        xfeat=xfeat,
        device=device,
    )
