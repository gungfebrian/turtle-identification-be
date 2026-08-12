from app.core.config import Settings
from app.core.device import resolve_device
from app.core.ml_state import ModelRegistry
from app.services.ml.mega_descriptor import MegaDescriptorEmbedder
from app.services.ml.xfeat_matcher import XFeatMatcher


def load_models(settings: Settings) -> ModelRegistry:
    device = resolve_device(settings.ml_device)
    mega_descriptor = MegaDescriptorEmbedder.load(settings, device)
    xfeat = XFeatMatcher.load(settings, device)
    return ModelRegistry(
        mega_descriptor=mega_descriptor,
        xfeat=xfeat,
        device=device,
    )
