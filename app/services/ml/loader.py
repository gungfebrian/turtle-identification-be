from app.core.config import Settings
from app.core.device import resolve_device
from app.core.ml_state import ModelRegistry
from app.services.ml.mega_descriptor import MegaDescriptorEmbedder
from app.services.ml.miewid_embedder import MiewIdEmbedder
from app.services.ml.xfeat_matcher import XFeatMatcher


def load_models(
    settings: Settings,
    *,
    include_mega_descriptor: bool = False,
) -> ModelRegistry:
    device = resolve_device(settings.ml_device)
    miewid = MiewIdEmbedder.load(settings, device)
    xfeat = XFeatMatcher.load(settings, device)
    mega_descriptor = (
        MegaDescriptorEmbedder.load(settings, device) if include_mega_descriptor else None
    )
    return ModelRegistry(
        miewid=miewid,
        xfeat=xfeat,
        device=device,
        mega_descriptor=mega_descriptor,
    )
