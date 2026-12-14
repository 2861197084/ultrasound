"""扇形扫描与物理方形网格之间的转换和心肌区域栅格化。"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates


def make_grid(geometry: dict, size: int, raw_shape: tuple) -> dict:
    depth = [float(geometry[k]) for k in ("depth_start_m", "depth_end_m")]
    tilt, width = float(geometry["tilt_rad"]), float(geometry["width_rad"])
    angles = [tilt - width / 2, tilt + width / 2]
    if not np.isfinite(depth + angles).all() or not 0 <= depth[0] < depth[1]:
        raise ValueError("Invalid sector depth")
    if not -np.pi < angles[0] < angles[1] < np.pi or size < 2:
        raise ValueError("Invalid sector angles or output size")
    if list(raw_shape) != geometry["grid_size"]:
        raise ValueError("Raw image shape differs from sector geometry")
    extrema = angles + [a for a in np.arange(-2, 3) * np.pi / 2 if angles[0] <= a <= angles[1]]
    corners = np.array([[r * np.sin(a), r * np.cos(a)] for r in depth for a in extrema])
    lower, upper = corners.min(0), corners.max(0)
    side = float(max(upper - lower))
    origin = (lower + upper - side) / 2
    spacing = side / (size - 1)
    pixel_to_mm = np.array(
        [[spacing * 1000, 0, origin[0] * 1000], [0, spacing * 1000, origin[1] * 1000], [0, 0, 1]]
    )
    # 与官方 scan conversion 一致：扇形顶点为物理原点，origo 不是平移量。
    return dict(
        size=size,
        origin_m=origin.tolist(),
        spacing_m=spacing,
        depth_m=depth,
        angles_rad=angles,
        raw_shape=list(raw_shape),
        pixel_to_mm=pixel_to_mm.tolist(),
        mm_to_pixel=np.linalg.inv(pixel_to_mm).tolist(),
        source_geometry=geometry,
    )


def pixels_to_m(points, grid):
    return np.asarray(points, dtype=np.float64) * grid["spacing_m"] + grid["origin_m"]


def m_to_pixels(points, grid):
    return (np.asarray(points, dtype=np.float64) - grid["origin_m"]) / grid["spacing_m"]


def m_to_raw(points, grid):
    """物理 (x,y) → 原始浮点 (column,row)，不是仿射变换。"""
    points = np.asarray(points, dtype=np.float64)
    radius, angle = np.linalg.norm(points, axis=-1), np.arctan2(points[..., 0], points[..., 1])
    d0, d1 = grid["depth_m"]
    a0, a1 = grid["angles_rad"]
    rows, cols = grid["raw_shape"]
    return np.stack(((angle - a0) / (a1 - a0) * (cols - 1), (radius - d0) / (d1 - d0) * (rows - 1)), axis=-1)


def raw_to_m(points, grid):
    points = np.asarray(points, dtype=np.float64)
    d0, d1 = grid["depth_m"]
    a0, a1 = grid["angles_rad"]
    rows, cols = grid["raw_shape"]
    angle = a0 + points[..., 0] / (cols - 1) * (a1 - a0)
    radius = d0 + points[..., 1] / (rows - 1) * (d1 - d0)
    return np.stack((radius * np.sin(angle), radius * np.cos(angle)), axis=-1)


def in_sector(points_m, grid):
    raw = m_to_raw(points_m, grid)
    rows, cols = grid["raw_shape"]
    return (
        np.isfinite(raw).all(-1)
        & (raw[..., 0] >= -1e-8)
        & (raw[..., 0] <= cols - 1 + 1e-8)
        & (raw[..., 1] >= -1e-8)
        & (raw[..., 1] <= rows - 1 + 1e-8)
    )


def scan_map(grid):
    yy, xx = np.mgrid[: grid["size"], : grid["size"]]
    points = pixels_to_m(np.stack((xx, yy), -1), grid)
    raw = m_to_raw(points, grid)
    return raw[..., ::-1].transpose(2, 0, 1), in_sector(points, grid)


def scan_convert(frames, grid):
    coordinates, sector = scan_map(grid)
    converted = []
    for frame in frames:
        # 掩码外归零；边缘用 nearest 避免浮点舍入使有效端点失效。
        values = map_coordinates(frame.astype(np.float32), coordinates, order=1, mode="nearest")
        converted.append(np.where(sector, np.rint(values).clip(0, 255), 0).astype(np.uint8))
    return np.stack(converted), sector


def polygon_area(points):
    points = np.asarray(points, dtype=np.float64)
    return (
        np.abs(
            np.sum(
                points[..., 0] * np.roll(points[..., 1], -1, axis=-1)
                - points[..., 1] * np.roll(points[..., 0], -1, axis=-1),
                axis=-1,
            )
        )
        / 2
    )


def wall_mask(points_px, size, sector):
    """同一帧五层轮廓间的四边形并集；只在两侧壁端封口，不跨心腔搭桥。"""
    points = np.asarray(points_px).reshape(-1, 5, 2)
    canvas = Image.new("1", (size, size))
    draw = ImageDraw.Draw(canvas)
    for left, right in zip(points[:-1], points[1:]):
        for layer in range(4):
            quad = [left[layer], right[layer], right[layer + 1], left[layer + 1]]
            draw.polygon([tuple(p) for p in quad], fill=1)
    return np.asarray(canvas) & sector
