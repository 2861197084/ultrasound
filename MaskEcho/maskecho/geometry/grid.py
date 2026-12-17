"""在位移控制网格上插值、传播查询点并检查局部折叠。"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def stencil(points, height, width):
    """返回双线性四邻点索引、权重及权重坐标导数；外部坐标须由调用者筛除。"""
    x, y = points[:, 0].clamp(0, width - 1), points[:, 1].clamp(0, height - 1)
    x0 = x.floor().long().clamp(max=width - 2)
    y0 = y.floor().long().clamp(max=height - 2)
    fx, fy = x - x0, y - y0
    indices = torch.stack(
        (y0 * width + x0, y0 * width + x0 + 1, (y0 + 1) * width + x0, (y0 + 1) * width + x0 + 1), dim=1
    )
    weights = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), dim=1)
    dx = torch.stack((fy - 1, 1 - fy, -fy, fy), dim=1)
    dy = torch.stack((fx - 1, -fx, 1 - fx, fx), dim=1)
    return indices, weights, dx, dy


def bilinear_sample(field, points, with_gradient=False):
    """field [C,H,W] → [N,C]；显式导数避免 grid_sample 二阶反传缺失。"""
    indices, weights, dx, dy = stencil(points, *field.shape[-2:])
    neighbors = field.flatten(1)[:, indices].permute(1, 0, 2)
    values = (neighbors * weights[:, None]).sum(-1)
    if with_gradient:
        gradient = torch.stack(((neighbors * dx[:, None]).sum(-1), (neighbors * dy[:, None]).sum(-1)), dim=-1)
        return values, gradient
    return values


def control_coordinates(grid, image_size):
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    ys = torch.linspace(0, height - 1, grid.shape[-2], device=grid.device, dtype=grid.dtype)
    xs = torch.linspace(0, width - 1, grid.shape[-1], device=grid.device, dtype=grid.dtype)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((x, y), dim=-1)


def displacement(grid, points, image_size=448):
    """任意 ED 查询点处的位移；控制网格包含完整图像的两端像素中心。"""
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    scale = points.new_tensor([(grid.shape[-1] - 1) / (width - 1), (grid.shape[-2] - 1) / (height - 1)])
    return bilinear_sample(grid, points * scale)


def track_points(grid, points, image_size=448):
    return points + displacement(grid, points, image_size)


def track_sequence(grids, points, image_size=448):
    """同一起点插值整段位移场。时间和坐标按通道展开，不在不同查询间传递信息。"""
    if grids.ndim != 4 or grids.shape[1] != 2 or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected grids [T,2,H,W] and xy queries [N,2]")
    shifts = displacement(grids.flatten(0, 1), points, image_size)
    return points[None] + shifts.reshape(len(points), len(grids), 2).transpose(0, 1)


@torch.no_grad()
def combine_directions(forward, reverse, image_size, sector=None):
    """将逆向轨迹拉回首帧网格。末帧位置由双向图像估计，不要求回到起点。"""
    if forward.shape != reverse.shape or forward.ndim != 4 or forward.shape[1] != 2:
        raise ValueError("Expected equal forward and reverse motion grids")
    origin = control_coordinates(forward, image_size).unsqueeze(0)
    bound = image_size - 1

    def sample(fields, points):
        return F.grid_sample(
            fields,
            (points * (2 / bound) - 1).expand(len(fields), -1, -1, -1),
            padding_mode="border",
            align_corners=True,
        )

    # 以正向终点为初猜，求 y + reverse[-1](y) = origin。
    target = origin + forward[-1:].movedim(1, -1)
    for _ in range(8):
        target = origin - sample(reverse[-1:], target).movedim(1, -1)
    back = sample(reverse, target).flip(0)
    residual = target - origin + back[:1].movedim(1, -1)
    valid = ((target >= 0) & (target <= bound)).all(dim=-1)[:, None]
    if sector is not None:
        valid &= sample(sector.reshape(1, 1, image_size, image_size).float(), target) > 0.99
    # 逆映射残差达 1 像素时，逆向权重减半。扇区外只用正向解。
    weight = 0.5 * valid / (1 + residual.square().sum(dim=-1)[:, None])
    return forward + weight * (back - back[:1] - forward)


def observe_boundary(grid, boundary, distance, valid=None, target_valid=None):
    """普通损失和显式校正共用同一残差、导数与有效性判据。"""
    height, width = distance.shape
    source_valid = (
        torch.ones(len(boundary), device=boundary.device, dtype=torch.bool) if valid is None else valid.bool()
    )
    bound = boundary.new_tensor([width - 1, height - 1])
    source_valid = source_valid & ((boundary >= 0) & (boundary <= bound)).all(-1)
    warped = track_points(grid, boundary, (height, width))
    active = source_valid & ((warped >= 0) & (warped <= bound)).all(-1)
    if target_valid is not None:
        active = active & (bilinear_sample(target_valid[None].to(grid.dtype), warped)[:, 0] > 0.999)
    residual, gradient = bilinear_sample(distance[None], warped, with_gradient=True)
    return residual[:, 0], gradient[:, 0], active


def difference_laplacian(value):
    horizontal = value[:, :, 1:] - value[:, :, :-1]
    vertical = value[:, 1:, :] - value[:, :-1, :]
    return (
        F.pad(horizontal, (1, 0, 0, 0))
        - F.pad(horizontal, (0, 1, 0, 0))
        + F.pad(vertical, (0, 0, 1, 0))
        - F.pad(vertical, (0, 0, 0, 1))
    )


def jacobian_determinant(grid, image_size):
    """与评估一致的像素有限差分判据，不宣称连续场的严格可逆性。"""
    size = (image_size, image_size) if isinstance(image_size, int) else image_size
    dense = F.interpolate(grid[None], size=size, mode="bilinear", align_corners=True)[0]
    dy, dx = torch.gradient(dense, dim=(1, 2))
    return (1 + dx[0]) * (1 + dy[1]) - dy[0] * dx[1]
