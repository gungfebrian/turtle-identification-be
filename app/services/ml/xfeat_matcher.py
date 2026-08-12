"""XFeat local feature matching for shortlist reranking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from scm_xfeat import XFeat

from app.core.config import Settings


@dataclass(frozen=True)
class XFeatImageFeatures:
    keypoints: torch.Tensor
    descriptors: torch.Tensor
    scores: torch.Tensor

    def to_cpu_dict(self) -> dict[str, object]:
        return {
            "keypoints": self.keypoints.detach().cpu(),
            "descriptors": self.descriptors.detach().cpu(),
            "scores": self.scores.detach().cpu(),
        }

    @classmethod
    def from_cpu_dict(cls, payload: dict[str, object]) -> XFeatImageFeatures:
        return cls(
            keypoints=payload["keypoints"],
            descriptors=payload["descriptors"],
            scores=payload["scores"],
        )


def xfeat_resize_tag(*, max_size: int | None, square_size: int | None) -> str:
    if square_size is not None:
        return f"sq{square_size}"
    if max_size is not None:
        return f"max{max_size}"
    return "native"


def load_xfeat_image(
    path: Path,
    *,
    flip: bool,
    device: torch.device,
    max_size: int | None = 800,
    square_size: int | None = None,
) -> torch.Tensor:
    """Load RGB image as (1, 3, H, W) float in [0, 1]."""
    pil_im = Image.open(path).convert("RGB")
    if flip:
        pil_im = ImageOps.mirror(pil_im)
    if square_size is not None:
        pil_im = pil_im.resize((square_size, square_size))
    elif max_size is not None:
        width, height = pil_im.size
        scale = max_size / max(width, height)
        pil_im = pil_im.resize((max(1, int(width * scale)), max(1, int(height * scale))))
    arr = np.asarray(pil_im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).to(device)[None]


class XFeatMatcher:
    """XFeat sparse detector/descriptor with MNN match-count similarity."""

    def __init__(
        self,
        model: XFeat,
        *,
        device: torch.device,
        top_k: int,
        max_size: int | None,
        square_size: int | None,
        min_cossim: float,
    ) -> None:
        self.model = model
        self.device = device
        self.top_k = top_k
        self.max_size = max_size
        self.square_size = square_size
        self.min_cossim = min_cossim
        self.resize_tag = xfeat_resize_tag(max_size=max_size, square_size=square_size)

    @classmethod
    def load(cls, settings: Settings, device: torch.device) -> XFeatMatcher:
        model = XFeat(top_k=settings.xfeat_top_k)
        model.net = model.net.to(device).eval()
        model.dev = device
        return cls(
            model,
            device=device,
            top_k=settings.xfeat_top_k,
            max_size=settings.xfeat_max_size,
            square_size=settings.xfeat_square_size,
            min_cossim=settings.xfeat_min_cossim,
        )

    def extract_features(self, path: Path, *, flip: bool = False) -> XFeatImageFeatures:
        image = load_xfeat_image(
            path,
            flip=flip,
            device=self.device,
            max_size=self.max_size,
            square_size=self.square_size,
        )
        with torch.inference_mode():
            out = self.model.detectAndCompute(image, top_k=self.top_k)[0]
        return XFeatImageFeatures(
            keypoints=out["keypoints"].detach().cpu(),
            descriptors=out["descriptors"].detach().cpu(),
            scores=out["scores"].detach().cpu(),
        )

    def match_count(self, left: XFeatImageFeatures, right: XFeatImageFeatures) -> int:
        if left.descriptors.numel() == 0 or right.descriptors.numel() == 0:
            return 0
        desc_a = left.descriptors.to(self.device)
        desc_b = right.descriptors.to(self.device)
        with torch.inference_mode():
            idx0, _ = self.model.match(desc_a, desc_b, min_cossim=self.min_cossim)
        return int(len(idx0))

    def compute_shortlist_similarity(
        self,
        query_features: Sequence[XFeatImageFeatures],
        database_features: Sequence[XFeatImageFeatures],
        shortlists: Sequence[Sequence[int]],
    ) -> np.ndarray:
        """Match each query only against MD shortlist indices."""
        n_query = len(query_features)
        n_database = len(database_features)
        if len(shortlists) != n_query:
            raise ValueError("shortlists length must match number of queries")
        sim = np.full((n_query, n_database), -np.inf, dtype=np.float64)
        for i in range(n_query):
            for j in shortlists[i]:
                sim[i, int(j)] = float(
                    self.match_count(query_features[i], database_features[int(j)])
                )
        return sim
