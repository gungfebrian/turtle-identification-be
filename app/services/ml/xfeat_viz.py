"""Side-by-side XFeat match threads (connecting lines between keypoints)."""

from __future__ import annotations

import colorsys
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from PIL.Image import Image as PILImage

GAP = 16


def draw_xfeat_threads(
    left: PILImage,
    right: PILImage,
    *,
    left_xy: np.ndarray,
    right_xy: np.ndarray,
    scores: np.ndarray | None = None,
    max_threads: int = 80,
) -> PILImage:
    """Draw query (left) | gallery (right) with colored match threads."""
    left_rgb = left.convert("RGB")
    right_rgb = right.convert("RGB")
    height = max(left_rgb.height, right_rgb.height)
    canvas = Image.new("RGB", (left_rgb.width + GAP + right_rgb.width, height), (12, 12, 16))
    canvas.paste(left_rgb, (0, 0))
    canvas.paste(right_rgb, (left_rgb.width + GAP, 0))
    draw = ImageDraw.Draw(canvas)

    n = min(len(left_xy), len(right_xy))
    if n == 0:
        return canvas
    order = np.arange(n)
    if scores is not None and len(scores) == n:
        order = np.argsort(-np.asarray(scores, dtype=np.float64))
    order = order[: min(max_threads, n)]

    offset = left_rgb.width + GAP
    for i, idx in enumerate(order):
        hue = (i * 0.6180339887) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
        color = (int(r * 255), int(g * 255), int(b * 255))
        x0, y0 = float(left_xy[idx][0]), float(left_xy[idx][1])
        x1, y1 = float(right_xy[idx][0]) + offset, float(right_xy[idx][1])
        draw.line([(x0, y0), (x1, y1)], fill=color, width=1)
        draw.ellipse((x0 - 2, y0 - 2, x0 + 2, y0 + 2), outline=color)
        draw.ellipse((x1 - 2, y1 - 2, x1 + 2, y1 + 2), outline=color)
    return canvas


def canvas_png_bytes(canvas: PILImage) -> bytes:
    buf = BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()
