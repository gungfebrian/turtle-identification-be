from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import torchvision.transforms as T
from PIL import Image, ImageOps

from app.core.config import Settings


class MegaDescriptorEmbedder:
    """Global embedding model for MegaDescriptor shortlist retrieval."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        device: torch.device,
        img_size: int,
    ) -> None:
        self.backbone = backbone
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
    def load(cls, settings: Settings, device: torch.device) -> MegaDescriptorEmbedder:
        backbone = timm.create_model(
            settings.mega_descriptor_model,
            num_classes=0,
            pretrained=True,
        )
        backbone.eval()
        backbone.to(device)
        return cls(backbone, device=device, img_size=settings.mega_descriptor_img_size)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            embeddings = self.backbone(images)
        return F.normalize(embeddings, dim=1)

    def encode_path(self, path: Path, *, flip: bool = False) -> torch.Tensor:
        pil_im = Image.open(path).convert("RGB")
        if flip:
            pil_im = ImageOps.mirror(pil_im)
        tensor = self.transform(pil_im).unsqueeze(0).to(self.device)
        return self.encode(tensor)[0]

