"""PIPsUS 对照中的相邻帧归一化互相关匹配。CPU 计算，无训练参数。"""

import numpy as np
from skimage.feature import match_template


def track(frames, xy, *, patch_radius=10, search_radius=40):
    """用上一帧预测位置的局部图块逐帧找峰。返回 [T,N,2] 像素坐标。"""
    if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")
    if not all(isinstance(r, int) and r > 0 for r in (patch_radius, search_radius)):
        raise ValueError("Expected positive integer radii")

    results = np.empty((len(frames), len(xy), 2))
    results[0] = xy
    radius = search_radius + patch_radius
    pad = radius + patch_radius
    images = np.pad(frames, ((0, 0), (pad, pad), (pad, pad)))
    for t in range(1, len(images)):
        for i, (x, y) in enumerate((results[t - 1] + pad).astype(int)):
            if not (radius <= x < 256 + 2 * pad - radius and radius <= y < 256 + 2 * pad - radius):
                raise ValueError(f"NCC search out of support at frame {t}, point {i}")
            r = patch_radius
            template = images[t - 1, y - r : y + r + 1, x - r : x + r + 1]
            search = images[t, y - radius : y + radius + 1, x - radius : x + radius + 1]
            if not np.ptp(template) or not np.ptp(search):
                raise ValueError(f"NCC undefined for constant patch at frame {t}, point {i}")
            scores = match_template(search, template, pad_input=True)
            row, col = np.unravel_index(scores.argmax(), scores.shape)
            results[t, i] = (x + col - radius - pad, y + row - radius - pad)
    return results
