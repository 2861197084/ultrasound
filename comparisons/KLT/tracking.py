"""用金字塔 Lucas–Kanade 光流跟踪给定点，不检测或替换角点。"""

import cv2
import numpy as np


def track(frames, xy):
    """输入 uint8 灰度序列 [T,256,256] 和首帧像素坐标 [N,2]，返回 [T,N,2]。"""
    if frames.dtype != np.uint8 or frames.ndim != 3 or frames.shape[1:] != (256, 256) or len(frames) < 2:
        raise ValueError("Expected uint8 grayscale frames [T,256,256], T >= 2")
    xy = np.asarray(xy, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not ((xy >= 0) & (xy <= 255)).all():
        raise ValueError("Expected nonempty, in-frame (x,y) queries in pixels")

    positions = np.empty((len(frames), len(xy), 2), dtype=np.float32)
    positions[0] = xy
    for t in range(1, len(frames)):
        points, status, _ = cv2.calcOpticalFlowPyrLK(
            frames[t - 1],
            frames[t],
            positions[t - 1],
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01),
            flags=0,
            minEigThreshold=1e-4,
        )
        # OpenCV 在 status=0 时不保证对应坐标有效。保留失败证据，不能删点或填入上一帧位置。
        failed = np.flatnonzero((status.ravel() == 0) | ~np.isfinite(points).all(axis=1))
        if failed.size:
            raise ValueError(f"KLT lost points at frame {t}: {failed.tolist()}")
        positions[t] = points
    return positions
