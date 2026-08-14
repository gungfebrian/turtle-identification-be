from __future__ import annotations

from dataclasses import dataclass

import torch

from app.core.config import get_settings
from app.core.ml_state import ModelRegistry


@dataclass(frozen=True)
class ModelComponentCheck:
    status: str
    detail: str | None = None
    embedding_dim: int | None = None
    keypoints_detected: int | None = None


@dataclass(frozen=True)
class ModelCheckResult:
    status: str
    device: str
    mega_descriptor: ModelComponentCheck
    xfeat: ModelComponentCheck


def _check_mega_descriptor(registry: ModelRegistry) -> ModelComponentCheck:
    settings = get_settings()
    embedder = registry.mega_descriptor
    try:
        dummy = torch.zeros(
            1,
            3,
            embedder.img_size,
            embedder.img_size,
            device=embedder.device,
        )
        embeddings = embedder.encode(dummy)
        if embeddings.ndim != 2 or embeddings.shape[0] != 1:
            return ModelComponentCheck(
                status="error",
                detail=f"unexpected embedding shape: {tuple(embeddings.shape)}",
            )
        norm = float(torch.linalg.vector_norm(embeddings[0]).item())
        if abs(norm - 1.0) > 1e-3:
            return ModelComponentCheck(
                status="error",
                detail=f"embedding not L2-normalized (norm={norm:.4f})",
            )
        return ModelComponentCheck(
            status="ok",
            detail=settings.mega_descriptor_model,
            embedding_dim=int(embeddings.shape[1]),
        )
    except Exception as exc:
        return ModelComponentCheck(status="error", detail=str(exc))


def _check_xfeat(registry: ModelRegistry) -> ModelComponentCheck:
    embedder = registry.xfeat
    square_size = embedder.square_size or 512
    try:
        dummy = torch.zeros(1, 3, square_size, square_size, device=embedder.device)
        with torch.inference_mode():
            output = embedder.model.detectAndCompute(dummy, top_k=embedder.top_k)[0]
        keypoints = output["keypoints"]
        return ModelComponentCheck(
            status="ok",
            detail=f"square_size={square_size}",
            keypoints_detected=int(keypoints.shape[0]),
        )
    except Exception as exc:
        return ModelComponentCheck(status="error", detail=str(exc))


def check_models(registry: ModelRegistry) -> ModelCheckResult:
    mega_descriptor = _check_mega_descriptor(registry)
    xfeat = _check_xfeat(registry)
    overall = "ok" if mega_descriptor.status == "ok" and xfeat.status == "ok" else "error"
    return ModelCheckResult(
        status=overall,
        device=str(registry.device),
        mega_descriptor=mega_descriptor,
        xfeat=xfeat,
    )
