from dataclasses import dataclass

import torch

from app.services.ml.mega_descriptor import MegaDescriptorEmbedder
from app.services.ml.miewid_embedder import MiewIdEmbedder
from app.services.ml.xfeat_matcher import XFeatMatcher


@dataclass(frozen=True)
class ModelRegistry:
    miewid: MiewIdEmbedder
    xfeat: XFeatMatcher
    device: torch.device
    mega_descriptor: MegaDescriptorEmbedder | None = None
