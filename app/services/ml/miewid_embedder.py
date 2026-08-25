"""MiewID-msv3 global embedding model (Conservation X Labs)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from transformers import AutoModel

from app.core.config import Settings
from app.core.device import resolve_device
from app.services.ml.bbox_crop import open_rgb_cropped

DEFAULT_MODEL_ID = "conservationxlabs/miewid-msv3"


class MiewIdEmbedder:
    """Wildlife re-ID backbone for shortlist retrieval (440×440, L2-normalized)."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        device: torch.device,
        img_size: int,
    ) -> None:
        self.model = model
        self.device = device
        self.img_size = img_size
        self.transform = T.Compose(
            [
                T.Resize([img_size, img_size]),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    @classmethod
    def load(cls, settings: Settings, device: torch.device | None = None) -> MiewIdEmbedder:
        resolved = device if device is not None else resolve_device(settings.ml_device)
        model_id = settings.miewid_model
        img_size = settings.miewid_img_size
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        model.eval()
        model.to(resolved)
        return cls(model, device=resolved, img_size=img_size)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            output = self.model(images)
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"Expected tensor embedding from MiewID, got {type(output)!r}")
        return F.normalize(output, dim=1)

    def encode_path(
        self,
        path: Path,
        *,
        flip: bool = False,
        bbox: list[float] | None = None,
    ) -> torch.Tensor:
        pil_im = open_rgb_cropped(path, flip=flip, bbox=bbox)
        tensor = self.transform(pil_im).unsqueeze(0).to(self.device)
        return self.encode(tensor)[0]

    def encode_paths(self, paths: list[Path], *, flip: bool = False) -> list[torch.Tensor]:
        tensors = [self.transform(open_rgb_cropped(path, flip=flip)) for path in paths]
        encoded = self.encode(torch.stack(tensors).to(self.device))
        return list(encoded)
