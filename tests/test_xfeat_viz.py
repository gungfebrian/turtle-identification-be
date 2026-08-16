from __future__ import annotations

import numpy as np
from PIL import Image

from app.services.ml.xfeat_viz import draw_xfeat_threads


def test_draw_xfeat_threads_joins_two_images_with_lines():
    left = Image.new("RGB", (32, 32), color=(20, 20, 20))
    right = Image.new("RGB", (32, 32), color=(30, 30, 30))
    canvas = draw_xfeat_threads(
        left,
        right,
        left_xy=np.array([[4.0, 8.0], [16.0, 16.0]]),
        right_xy=np.array([[4.0, 8.0], [20.0, 4.0]]),
        scores=np.array([0.9, 0.2]),
        max_threads=8,
    )
    assert canvas.size == (32 + 16 + 32, 32)
    assert canvas.mode == "RGB"
    pixels = np.asarray(canvas)
    # A thread pixel should differ from the dark backgrounds.
    mid = pixels[:, 32:48]
    assert mid.reshape(-1, 3).max() > 40
