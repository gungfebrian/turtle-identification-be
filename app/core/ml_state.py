from dataclasses import dataclass

import torch

from app.services.ml.miewid_embedder import MiewIdEmbedder
from app.services.ml.xfeat_matcher import XFeatMatcher


@dataclass(frozen=True)
class ModelRegistry:
    miewid: MiewIdEmbedder
    xfeat: XFeatMatcher
    device: torch.device
