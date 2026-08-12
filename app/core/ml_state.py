from dataclasses import dataclass

import torch

from app.services.ml.mega_descriptor import MegaDescriptorEmbedder
from app.services.ml.xfeat_matcher import XFeatMatcher


@dataclass(frozen=True)
class ModelRegistry:
    mega_descriptor: MegaDescriptorEmbedder
    xfeat: XFeatMatcher
    device: torch.device
