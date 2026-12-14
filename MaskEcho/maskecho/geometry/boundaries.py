"""由二值区域提取有符号距离与亚像素边界。"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage.measure import find_contours


def signed_distance(mask):
    """像素单位，心肌内部为负；空 / 全前景没有可用零水平集。"""
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        raise ValueError("Cannot construct a boundary from an empty or full mask")
    return (distance_transform_edt(~mask) - distance_transform_edt(mask)).astype(np.float32)


def sample_boundary(distance, max_points=512):
    """各连通零水平线按弧长分配预算；返回亚像素 (x,y)，不建立材料对应。"""
    contours = [c[:, ::-1].copy() for c in find_contours(distance, 0)]
    contours = [c for c in contours if len(c) >= 2]
    if not contours:
        return np.empty((0, 2), np.float32)
    arcs = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))] for c in contours]
    lengths = np.array([a[-1] for a in arcs])
    quotas = max_points * lengths / lengths.sum()
    counts = np.floor(quotas).astype(int)
    counts[np.argsort(-(quotas - counts))[: max_points - counts.sum()]] += 1
    points = []
    for contour, arc, count in zip(contours, arcs, counts):
        if count:
            positions = (np.arange(count) + 0.5) * arc[-1] / count
            points.append(np.stack([np.interp(positions, arc, contour[:, k]) for k in (0, 1)], axis=-1))
    return np.concatenate(points).astype(np.float32)


def mask_geometry(mask, sector=None, max_points=512):
    """识别扇区裁切；真实预测 mask 的人工基底封口仍需调用者提供标记。"""
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        return dict(
            distance=None,
            boundary=np.empty((0, 2), np.float32),
            valid=np.empty(0, bool),
            status="empty" if not mask.any() else "full",
        )
    distance = signed_distance(mask)
    boundary = sample_boundary(distance, max_points)
    h, w = mask.shape
    valid = (boundary[:, 0] > 1) & (boundary[:, 0] < w - 2) & (boundary[:, 1] > 1) & (boundary[:, 1] < h - 2)
    if sector is not None:
        margin = distance_transform_edt(np.pad(np.asarray(sector, bool), 1))[1:-1, 1:-1]
        valid &= map_coordinates(margin, boundary.T[::-1], order=1, mode="constant", cval=0) > 2
    return dict(distance=distance, boundary=boundary, valid=valid, status="ok")
