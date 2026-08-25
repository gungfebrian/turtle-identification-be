"""Dataset head bbox crop (Wildlife ``img_load='bbox'`` xywh protocol)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps


def parse_bbox_xywh(bbox: Sequence[float] | list[float] | None) -> tuple[int, int, int, int] | None:
    if bbox is None:
        return None
    if isinstance(bbox, float) and np.isnan(bbox):
        return None
    try:
        vals = [float(v) for v in bbox]
    except TypeError:
        return None
    if len(vals) != 4:
        return None
    x, y, w, h = vals
    if w <= 0 or h <= 0:
        return None
    return int(round(x)), int(round(y)), int(round(w)), int(round(h))


def apply_bbox_xywh(pil_im: Image.Image, bbox: Sequence[float] | list[float] | None) -> Image.Image:
    parsed = parse_bbox_xywh(bbox)
    if parsed is None:
        return pil_im
    x, y, w, h = parsed
    return pil_im.crop((x, y, x + w, y + h))


def open_rgb_cropped(
    path: Path,
    *,
    flip: bool = False,
    bbox: Sequence[float] | list[float] | None = None,
) -> Image.Image:
    # The mobile client may retain EXIF orientation after editing the crop.
    # Apply it before matching so keypoints and the displayed preview agree.
    pil_im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    pil_im = apply_bbox_xywh(pil_im, bbox)
    if flip:
        pil_im = ImageOps.mirror(pil_im)
    return pil_im
